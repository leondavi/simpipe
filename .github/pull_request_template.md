## What this changes

<!-- What the change does and why. Link the issue it fixes, if any. -->

## How it was checked

<!-- Commands you ran, tests you added, and for a timing change the expected
     closed-form or first-principles result. -->

## Checklist

- [ ] `cargo fmt --all` and `cargo clippy --workspace --all-targets --release -- -D warnings` are clean
- [ ] `cargo test --workspace --release` passes (and `pytest -q tests/python` if the Python package or bindings changed)
- [ ] New behaviour has tests; results stay deterministic, and default results are unchanged unless this is a correctness fix
- [ ] New configuration parameters are validated and documented (`python3 docs/tools/build_docs.py` passes)
- [ ] Documentation and examples are updated where behaviour changed
