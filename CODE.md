# CODE.md - gate-policy

Binding standards manifest for `gate-policy`.

## Conventions by reference

Library: agent-enhanced-project

- rust @ plugins/rust/CONVENTIONS.md (v0.43.0)

## Project deviations and additions

### Public crates.io naming deviation (D7)

- `lang-style/N-1` (`E`/`F`/`I` type prefixes) is intentionally overridden for this repository by owner decision D7 (2026-12-11). As a standalone public crates.io library, public and internal Rust types use idiomatic PascalCase (`Gate`, `GateNode`, `Policy`, `SelectionSource`, `GateBuilder`, `TraceSink`).
- All other AEP Rust conventions remain strictly binding: `unsafe_code = "forbid"`, zero direct or indirect recursion, explicit types on all bindings/signatures, flat inverted negative guards, zero single-letter identifiers, `missing_docs = "deny"`, `indexing_slicing = "deny"`, `as_conversions = "deny"`, `arithmetic_side_effects = "deny"`, `wildcard_enum_match_arm = "deny"`.

### Strict no_std layering (D10, G3)

- `std_instead_of_core`, `std_instead_of_alloc`, and `alloc_instead_of_core` are set to `deny` in `Cargo.toml` (stricter than the AEP `std` consumer baseline) to guarantee `#![no_std]` integrity across `--no-default-features`, `alloc`, `serde`, and `codegen`.
- Toolchain pins stable 1.95.0 (edition 2024) so COSMOS, AEP, Singularity Engine, and Clan Battles can all consume the published crate.

## Content classifications

`.gitignore`, `LICENSE-MIT` and `LICENSE-APACHE` contain ignore patterns and license text. The non-code classification applies only to these three paths.

## Verification

- `cargo fmt --all -- --check`
- `cargo clippy --no-default-features -- -D warnings`
- `cargo clippy --no-default-features --features alloc -- -D warnings`
- `cargo clippy --no-default-features --features alloc,serde -- -D warnings`
- `cargo clippy --no-default-features --features alloc,serde,codegen -- -D warnings`
- `cargo check --target wasm32-unknown-unknown --no-default-features --features alloc,serde`
- `cargo test --all-features`
- `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features`
