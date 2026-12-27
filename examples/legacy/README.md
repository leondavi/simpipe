# Legacy simpipe (v1) experiments

The original simpipe, built by David Leon and Yossi Eni, was a Python model
of a multithreaded in-order pipeline. It replays instruction traces sampled
from gem5 (FlexCPU running RISC-V code). Its sources and history are at
[leondavi/legacy_simpipe](https://github.com/leondavi/legacy_simpipe).

This folder lets you rerun those experiments on today's engine.
`simpipe legacy` takes the v1 parameters (`NUM_THREADS`, `ISSUE_POLICY`,
`NUM_STAGES`, ...), maps them onto the `simpipe-mt` in-order core and
replays the same traces natively in Rust, so you don't need a Python
installation.

| File | Contents |
|---|---|
| `traces/histtab_tid_0_ctr_0.csv` | A gem5 trace of 49 instructions, in the v1 format |
| `traces/dummy.csv` | A 6-instruction trace for quick checks |

A trace is a CSV file with at least the `pc` and `m_inst` (instruction
word) columns. A directory of `histtab_tid_<n>.csv` files is read as one
trace, in file order.

## Commands

```sh
# The v1 parameters, their defaults, the configuration keys they set and
# the original regression permutations
simpipe legacy params

# One run with v1 parameters (names in any letter case)
simpipe legacy run examples/legacy/traces/histtab_tid_0_ctr_0.csv \
    -P NUM_THREADS=2 -P ISSUE_POLICY=RR -P NUM_STAGES=5

# The configuration those parameters translate to
simpipe legacy config -P NUM_THREADS=2 -P ISSUE_POLICY=RR --toml

# The original regression: 324 points, in parallel, as CSV
simpipe legacy regression examples/legacy/traces/histtab_tid_0_ctr_0.csv --csv rgr.csv

# Your own permutations; one value fixes a parameter for every point
simpipe legacy regression examples/legacy/traces/histtab_tid_0_ctr_0.csv \
    -P NUM_THREADS=1,2,4 -P ISSUE_POLICY=RR,EVENT,COARSE -P BP_EN=true

# The original permutations with BP_EN added and NUM_THREADS replaced
simpipe legacy regression examples/legacy/traces/histtab_tid_0_ctr_0.csv \
    --rgr -P BP_EN=true -P NUM_THREADS=8 --json rgr.json
```

The regression prints one CSV row per point, the parameters first. The
second regression above, for example:

```text
NUM_THREADS,ISSUE_POLICY,BP_EN,IPC,TICKS,COMMITTED_INSTS,MISPREDICTS
1,RR,true,0.533,92,49,5
1,EVENT,true,0.533,92,49,5
1,COARSE,true,0.533,92,49,5
2,RR,true,0.803,122,98,9
2,EVENT,true,0.824,119,98,9
2,COARSE,true,0.824,119,98,9
4,RR,true,0.966,203,196,17
4,EVENT,true,0.966,203,196,15
4,COARSE,true,0.966,203,196,16
```

Once simpipe is installed, these trace paths work from any directory: a path
that doesn't exist is looked up among the bundled examples.

The same functions are in Python as `simpipe.legacy`
(`legacy.run`, `legacy.regression`, `legacy.to_config`); see
[`examples/python/legacy_regression.py`](../python/legacy_regression.py).
The guide's [Legacy simpipe (v1)](https://leondavi.github.io/simpipe/guide/running-programs.html#legacy-simpipe-v1)
section documents the mapping.
