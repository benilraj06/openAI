#!/usr/bin/env bash
# Build the Rust neural-network engine to WebAssembly and copy it into web/.
set -euo pipefail
cd "$(dirname "$0")"
rustup target add wasm32-unknown-unknown >/dev/null 2>&1 || true
(cd wasm && cargo test --release --quiet && cargo build --release --target wasm32-unknown-unknown)
cp wasm/target/wasm32-unknown-unknown/release/neuralnet.wasm web/nn.wasm
echo "Built web/nn.wasm ($(wc -c < web/nn.wasm) bytes)"
