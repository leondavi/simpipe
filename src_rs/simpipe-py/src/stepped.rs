//! An owned, stepped GPU launch for Python.
//!
//! [`LaunchRun`] borrows the device, the kernel and the parameters for
//! its lifetime, which a Python object cannot express. [`Launch`] owns all
//! three on the heap and keeps the run that borrows them next to them. The
//! run is always dropped (or consumed by `finish`) before the owned parts are
//! freed or handed back, so the borrows never outlive what they point to.

use simpipe_core::gpu::{Gpu, Kernel, LaunchRun, LaunchStats};
use simpipe_core::SimError;

/// A launch in progress together with the device, kernel and parameters
/// that it borrows.
pub struct Launch {
    /// Borrows `*gpu`, `*kernel` and `*params`; `None` only while being torn
    /// down.
    run: Option<LaunchRun<'static>>,
    gpu: *mut Gpu,
    kernel: *mut Kernel,
    params: *mut [u32],
}

// SAFETY: `Launch` exclusively owns the three heap allocations behind its
// pointers (nothing else refers to them), and `Gpu`, `Kernel`, `[u32]` and
// `LaunchRun` are `Send` (checked below), so moving the whole to another
// thread is sound. It is used behind a `Mutex`, never shared unsynchronized.
unsafe impl Send for Launch {}

const _: () = {
    const fn send<T: Send>() {}
    send::<Gpu>();
    send::<Kernel>();
    send::<LaunchRun<'static>>();
};

impl Launch {
    /// Start a launch of `kernel` on `dev`. On error the device comes back
    /// with the error.
    pub fn begin(
        dev: Gpu,
        kernel: Kernel,
        grid: [u32; 3],
        block: [u32; 3],
        params: Vec<u32>,
    ) -> Result<Launch, Box<(Gpu, SimError)>> {
        let gpu = Box::into_raw(Box::new(dev));
        let kernel = Box::into_raw(Box::new(kernel));
        let params = Box::into_raw(params.into_boxed_slice());
        // SAFETY: the three pointers come from `Box::into_raw` just above and
        // stay valid and unaliased until `free` turns them back into boxes,
        // which happens only after the run has been dropped or consumed.
        let started = unsafe { (*gpu).begin_launch(&*kernel, grid, block, &*params) };
        match started {
            Ok(run) => {
                // SAFETY: only the lifetime changes; see the type's comment.
                let run: LaunchRun<'static> = unsafe { std::mem::transmute::<LaunchRun<'_>, LaunchRun<'static>>(run) };
                Ok(Launch { run: Some(run), gpu, kernel, params })
            }
            Err(e) => {
                let mut l = Launch { run: None, gpu, kernel, params };
                Err(Box::new((l.free(), e)))
            }
        }
    }

    /// The run, to step and inspect.
    pub fn run(&mut self) -> &mut LaunchRun<'static> {
        self.run.as_mut().expect("a live launch has its run")
    }

    /// Run to the end; returns the device and the final statistics.
    pub fn finish(mut self) -> (Gpu, Result<LaunchStats, SimError>) {
        let res = self.run.take().expect("a live launch has its run").finish();
        (self.free(), res)
    }

    /// Stop here and return the device (memory keeps what was written).
    pub fn abandon(mut self) -> Gpu {
        self.run = None;
        self.free()
    }

    /// Free the kernel and parameters and return the device. The run must be
    /// gone already. Leaves dangling pointers: call once, then forget `self`
    /// (`Drop` does nothing once `gpu` is null).
    fn free(&mut self) -> Gpu {
        debug_assert!(self.run.is_none());
        // SAFETY: the run that borrowed these allocations is gone, they came
        // from `Box::into_raw` and are turned back exactly once (the pointers
        // are nulled so `Drop` skips them).
        unsafe {
            drop(Box::from_raw(self.kernel));
            drop(Box::from_raw(self.params));
            let dev = *Box::from_raw(self.gpu);
            self.gpu = std::ptr::null_mut();
            dev
        }
    }
}

impl Drop for Launch {
    fn drop(&mut self) {
        if !self.gpu.is_null() {
            self.run = None;
            drop(self.free());
        }
    }
}
