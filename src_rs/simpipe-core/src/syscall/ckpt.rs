//! Checkpoint state of the Linux environment (see [`crate::checkpoint`]).
//! Everything a program can observe is saved; the host-side settings
//! (`echo`, strict syscalls) are configuration, set again by whoever
//! restores the environment.

use super::*;
use crate::checkpoint::{Dec, Enc, TAG_ENV};
use crate::guest_time::ClockState;
use crate::guestfs::{Entry, GuestFs, Inode, OpenFile, Target};
use crate::types::{SimError, SimResult};

fn bad(what: &str) -> SimError {
    SimError::Load(format!("checkpoint: invalid {what}"))
}

fn put_fd(e: &mut Enc, fd: &Fd) {
    let (tag, a, b) = match *fd {
        Fd::Stdin => (0, 0, 0),
        Fd::Stdout => (1, 0, 0),
        Fd::Stderr => (2, 0, 0),
        Fd::File { ofd } => (3, ofd, 0),
        Fd::Dir { ofd } => (4, ofd, 0),
        Fd::Null => (5, 0, 0),
        Fd::Zero => (6, 0, 0),
        Fd::Urandom => (7, 0, 0),
    };
    e.u8(tag);
    e.u64(a);
    e.u64(b);
}

fn get_fd(d: &mut Dec, fs: &GuestFs) -> SimResult<Fd> {
    let (tag, a, _) = (d.u8()?, d.u64()?, d.u64()?);
    let open = |k: u64, dir: bool| fs.open.get(&k).is_some_and(|o| matches!(o.target, Target::Dir(_)) == dir);
    Ok(match tag {
        0 => Fd::Stdin,
        1 => Fd::Stdout,
        2 => Fd::Stderr,
        3 if open(a, false) => Fd::File { ofd: a },
        4 if open(a, true) => Fd::Dir { ofd: a },
        5 => Fd::Null,
        6 => Fd::Zero,
        7 => Fd::Urandom,
        _ => return Err(bad("file descriptor")),
    })
}

impl LinuxEnv {
    /// Write the environment section (`instret`: the process's retired
    /// instructions, for its clock).
    pub(crate) fn save_checkpoint(&self, e: &mut Enc, instret: u64) {
        e.tag(TAG_ENV);
        e.u64(self.brk);
        e.u64(self.brk_base);
        e.u64(self.mmap_top);
        e.bytes(&self.stdout);
        e.bytes(&self.stdin);
        e.u64(self.stdin_pos as u64);
        e.u64(self.rng);
        e.u64(self.roi_events.len() as u64);
        for (n, begin) in &self.roi_events {
            e.u64(*n);
            e.bool(*begin);
        }
        e.u64(self.syscall_count);
        for map in [&self.mmap_free, &self.unknown] {
            e.u64(map.len() as u64);
            for (k, v) in map {
                e.u64(*k);
                e.u64(*v);
            }
        }
        e.u8(match self.abi {
            Abi::Generic => 0,
            Abi::X86_64 => 1,
        });
        e.u64(self.sigact.len() as u64);
        for act in &self.sigact {
            for w in act {
                e.u64(*w);
            }
        }
        e.u64(self.sigmask);
        e.u64(self.sigpending);
        e.u64(self.slept_ns);
        let clock = self.clock.save(instret);
        e.u64(clock.cycles);
        e.u64(clock.ns);
        e.u64(clock.khz);
        save_fs(e, &self.fs);
        e.str(&self.cwd);
        e.u64(self.fds.len() as u64);
        for (n, fd) in &self.fds {
            e.u64(*n);
            put_fd(e, fd);
        }
    }

    /// Rebuild an environment from its section, for a process at `instret`
    /// retired instructions.
    pub(crate) fn restore_checkpoint(d: &mut Dec, instret: u64) -> SimResult<Self> {
        d.tag(TAG_ENV)?;
        let mut env = LinuxEnv::new(0);
        env.brk = d.u64()?;
        env.brk_base = d.u64()?;
        env.mmap_top = d.u64()?;
        env.stdout = capture::OutputCapture::from_kept(d.bytes()?.to_vec());
        env.stdin = d.bytes()?.to_vec();
        env.stdin_pos = d.u64()? as usize;
        if env.stdin_pos > env.stdin.len() || env.brk < env.brk_base {
            return Err(bad("process state"));
        }
        env.rng = d.u64()?;
        let n = d.len(9)?;
        for _ in 0..n {
            let at = d.u64()?;
            env.roi_events.push((at, d.bool()?));
        }
        env.syscall_count = d.u64()?;
        for i in 0..2 {
            let n = d.len(16)?;
            let mut map = BTreeMap::new();
            for _ in 0..n {
                let k = d.u64()?;
                map.insert(k, d.u64()?);
            }
            if i == 0 {
                env.mmap_free = map;
            } else {
                env.unknown = map;
            }
        }
        env.abi = match d.u8()? {
            0 => Abi::Generic,
            1 => Abi::X86_64,
            _ => return Err(bad("ABI")),
        };
        let n = d.len(32)?;
        if n != env.sigact.len() {
            return Err(bad("signal table"));
        }
        for act in env.sigact.iter_mut() {
            for w in act.iter_mut() {
                *w = d.u64()?;
            }
        }
        env.sigmask = d.u64()?;
        env.sigpending = d.u64()?;
        env.slept_ns = d.u64()?;
        let clock = ClockState { cycles: d.u64()?, ns: d.u64()?, khz: d.u64()? };
        env.clock.restore(clock, instret);
        env.fs = restore_fs(d)?;
        env.cwd = d.str()?;
        let n = d.len(25)?;
        env.fds.clear();
        for _ in 0..n {
            let k = d.u64()?;
            if k >= MAX_FD {
                return Err(bad("file descriptor"));
            }
            let fd = get_fd(d, &env.fs)?;
            env.fds.insert(k, fd);
        }
        Ok(env)
    }
}

/// The guest file system: inputs, names, inodes and open file descriptions
/// (see [`GuestFs`]).
fn save_fs(e: &mut Enc, fs: &GuestFs) {
    e.u64(fs.inputs.len() as u64);
    for f in &fs.inputs {
        e.str(&f.path);
        e.bytes(&f.data);
        e.raw(&f.sha256);
    }
    e.u64(fs.tree.len() as u64);
    for (path, entry) in &fs.tree {
        e.str(path);
        match *entry {
            Entry::File(k) => {
                e.u8(0);
                e.u64(k);
                e.u32(0);
            }
            Entry::Dir { ino, mode } => {
                e.u8(1);
                e.u64(ino);
                e.u32(mode);
            }
        }
    }
    e.u64(fs.inodes.len() as u64);
    for (k, n) in &fs.inodes {
        e.u64(*k);
        // The whole file, its sparse tail as zeros (the format of a file
        // that has none).
        e.u64(n.size);
        e.raw(&n.data);
        let zeros = [0u8; 4096];
        let mut gap = n.size - n.data.len() as u64;
        while gap > 0 {
            let k = gap.min(zeros.len() as u64);
            e.raw(&zeros[..k as usize]);
            gap -= k;
        }
        e.u64(n.ino);
        e.u32(n.mode);
        e.u32(n.nlink);
    }
    e.u64(fs.open.len() as u64);
    for (k, o) in &fs.open {
        e.u64(*k);
        match &o.target {
            Target::File(f) => {
                e.u8(0);
                e.u64(*f);
            }
            Target::Dir(p) => {
                e.u8(1);
                e.str(p);
            }
        }
        e.u64(o.pos);
        e.u64(o.flags);
        e.u32(o.refs);
    }
    e.u64(fs.next_key);
    e.u64(fs.created);
    e.u32(fs.umask);
}

fn restore_fs(d: &mut Dec) -> SimResult<GuestFs> {
    let mut fs = GuestFs::new();
    let n = d.len(48)?;
    for _ in 0..n {
        let path = d.str()?;
        let data = std::sync::Arc::new(d.bytes()?.to_vec());
        let sha256 = d.raw(32)?.try_into().unwrap();
        fs.inputs.push(GuestFile { path, data, sha256 });
    }
    fs.tree.clear();
    let n = d.len(21)?;
    for _ in 0..n {
        let path = d.str()?;
        let (tag, a, mode) = (d.u8()?, d.u64()?, d.u32()?);
        let entry = match tag {
            0 => Entry::File(a),
            1 => Entry::Dir { ino: a, mode },
            _ => return Err(bad("file system entry")),
        };
        fs.tree.insert(path, entry);
    }
    let n = d.len(32)?;
    for _ in 0..n {
        let k = d.u64()?;
        let bytes = d.bytes()?;
        // Trailing zeros come back sparse.
        let have = bytes.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
        let data = std::sync::Arc::new(bytes[..have].to_vec());
        let size = bytes.len() as u64;
        let (ino, mode, nlink) = (d.u64()?, d.u32()?, d.u32()?);
        fs.inodes.insert(k, Inode { data, size, ino, mode, nlink });
    }
    let n = d.len(29)?;
    for _ in 0..n {
        let k = d.u64()?;
        let target = match d.u8()? {
            0 => Target::File(d.u64()?),
            1 => Target::Dir(d.str()?),
            _ => return Err(bad("open file")),
        };
        let (pos, flags, refs) = (d.u64()?, d.u64()?, d.u32()?);
        fs.open.insert(k, OpenFile { target, pos, flags, refs });
    }
    fs.next_key = d.u64()?;
    fs.created = d.u64()?;
    fs.umask = d.u32()?;
    // Every reference must resolve.
    let file_ok = |k: &u64| fs.inodes.contains_key(k);
    let tree_ok = fs.tree.get("/").is_some_and(|e| matches!(e, Entry::Dir { .. }))
        && fs.tree.values().all(|e| match e {
            Entry::File(k) => file_ok(k),
            Entry::Dir { .. } => true,
        });
    let open_ok = fs.open.values().all(|o| match &o.target {
        Target::File(k) => file_ok(k),
        Target::Dir(_) => true,
    });
    let keys_ok = fs.inodes.keys().chain(fs.open.keys()).all(|&k| k <= fs.next_key);
    if !(tree_ok && open_ok && keys_ok) {
        return Err(bad("file system"));
    }
    // Files still as given share their input's data again, and the rest
    // count as written.
    for (path, e) in &fs.tree {
        if let (Entry::File(k), Some(f)) = (e, fs.inputs.iter().find(|f| &f.path == path)) {
            let n = fs.inodes.get_mut(k).unwrap();
            if n.size == f.data.len() as u64
                && f.data[..n.data.len()] == n.data[..]
                && f.data[n.data.len()..].iter().all(|&b| b == 0)
            {
                n.data = f.data.clone();
            }
        }
    }
    fs.held = fs.inodes.keys().map(|&k| fs.held_by(k)).sum();
    Ok(fs)
}
