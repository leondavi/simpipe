# Security policy

## Supported versions

Security fixes are made in the latest release only. Please check that a problem
still happens with the latest release (or the `master` branch) before reporting
it.

| Version | Supported |
|---|---|
| Latest release | Yes |
| Older releases | No |

## What counts as a security problem

simpipe runs guest programs, kernels and configuration files that may come from
someone else, for example in a course where students submit programs. The
simulator is meant to keep them contained. Please report privately anything that
breaks that, for example:

- a guest program that reads host files other than those given with `--file` or
  `--mount`, writes host files, or runs host commands;
- an ELF file, assembly source, SPIR-V module, OpenCL kernel, configuration file
  or statistics file that makes simpipe, the Python package or the desktop app
  execute attacker-controlled code or corrupt memory;
- a problem in the installers (`scripts/install.sh`, the `.deb`, `.pkg` or `.dmg`
  packages, or the Python wheels) that could compromise the machine installing them.

A guest program that makes the simulator stop with an error, run for a long time
or use a lot of memory is not a vulnerability: use `--max-insts`, `--max-cycles`
and `sim.max_guest_mem_mb` to bound runs. Wrong simulation results are bugs;
report them as ordinary issues.

## How to report

Use GitHub's private vulnerability reporting: open
<https://github.com/leondavi/simpipe/security/advisories/new> (the **Report a
vulnerability** button under the repository's **Security** tab). Only the
maintainer, David Leon, can see the report. Please include:

- the simpipe version (`simpipe --version`) and your operating system;
- the input that triggers the problem (program, kernel or configuration) and the
  exact command;
- what you observed and what an attacker could achieve.

Please do not open a public issue, pull request or discussion about a
vulnerability before a fix is released.

## What happens next

You will get an acknowledgement on the report, normally within a week. The fix
is developed privately, released, and then the advisory is published with
credit to the reporter, unless you prefer not to be named.
