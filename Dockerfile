# simpipe command line tool with the bundled benchmarks and examples.
#
#   docker build -t simpipe .
#   docker run --rm simpipe simpipe run coremark -q
#   docker run --rm -v "$PWD":/work -u "$(id -u):$(id -g)" simpipe simpipe run prog.elf --json out.json
#
# The build stage compiles the CLI; the runtime stage is a slim Debian with
# the binary in /usr/bin and the examples in /usr/share/simpipe/examples, so
# bundled programs run by name (`simpipe run coremark`, `dep_chain.s`).
# The desktop app and the Python package are not in the image.

FROM rust:1-bookworm AS build
WORKDIR /src
RUN command -v python3 >/dev/null || { apt-get update && apt-get install -y --no-install-recommends python3 && rm -rf /var/lib/apt/lists/*; }
COPY Cargo.toml Cargo.lock rustfmt.toml ./
COPY src_rs src_rs
COPY scripts scripts
RUN cargo build --release --locked -p simpipe-cli \
    && strip target/release/simpipe \
    && mkdir -p /out \
    && cp target/release/simpipe /out/ \
    && python3 scripts/third_party_licenses.py -p simpipe-cli \
        --target "$(rustc -vV | sed -n 's/^host: //p')" -o /out/THIRD-PARTY-LICENSES.txt

FROM debian:bookworm-slim
LABEL org.opencontainers.image.title="simpipe" \
      org.opencontainers.image.description="Cycle-level CPU and GPU micro-architecture simulator (command line tool and bundled examples)" \
      org.opencontainers.image.source="https://github.com/leondavi/simpipe" \
      org.opencontainers.image.url="https://leondavi.github.io/simpipe/" \
      org.opencontainers.image.documentation="https://leondavi.github.io/simpipe/guide/" \
      org.opencontainers.image.authors="David Leon" \
      org.opencontainers.image.licenses="GPL-3.0-or-later"
COPY --from=build /out/simpipe /usr/bin/simpipe
COPY examples /usr/share/simpipe/examples
COPY README.md LICENSE CHANGELOG.md /usr/share/doc/simpipe/
COPY --from=build /out/THIRD-PARTY-LICENSES.txt /usr/share/doc/simpipe/
WORKDIR /work
CMD ["simpipe", "--help"]
