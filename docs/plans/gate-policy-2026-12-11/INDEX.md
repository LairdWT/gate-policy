# Build, verify, and publish gate-policy 0.1.0

## Outcome

Standalone `#![no_std]` crate `gate-policy` separates leaf predicate `match` statements from flat topological boolean arenas (`Gate`) and ordered selection policies (`Policy`) with mandatory explicit fallbacks, iterative short-circuit evaluation, `const fn` support on stable Rust `1.95.0`, feature-gated `serde` codecs, and a zero-dependency `codegen` emitter. Spokes S01 through S05 are implemented and verified (12/12 green: 4-slice clippy, wasm32 check, 33/33 tests, rustdoc, publish dry-run); S06 awaits owner crates.io publish credentials.

## Decisions

- D1 (2026-12-11): Publish `gate-policy` as a standalone `#![no_std]` crate (`MIT OR Apache-2.0`, MSRV `1.95.0`, edition `2024`) consumed by AEP, COSMOS, Singularity Engine, and ClanBattles.
- D2 (2026-12-11): Separate `Gate` (boolean arena) from `Policy` (ordered rule list with mandatory explicit `fallback` and `SelectionSource`).
- D3 (2026-12-11): Enforce flat topological arenas (`child < parent`), zero recursion, `#![forbid(unsafe_code)]`, bounded stack `[EvalFrame; 64]`, and caller-owned scratch for deeper limits.
- D4 (2026-12-11): Support stable `1.95.0` `const fn` evaluation over `LeafId(u16)` using `split_at_checked` plus hygiene-clean `macro_rules!` DSL and `const` assertions.
- D5 (2026-12-11): Support 11 gate operators (`True`, `False`, `Leaf`, `Not`, `And`, `Or`, `Xor`, `Nand`, `Nor`, `Implies`, `Xnor`) with left-to-right short-circuit polarity on `And`/`Or`/`Nand`/`Nor`/`Implies` and balanced `all`/`any` builders.
- D6 (2026-12-11): Keep runtime evaluation allocation-free and expose `TraceSink` (`SliceTraceSink` in `no_std`, `VecTraceSink` under `alloc`).
- D7 (2026-12-11): Use unprefixed PascalCase public names (`Gate`, `GateNode`, `Policy`, `TraceSink`) under recorded `CODE.md` and `.aep/standards.json` `lang-style/N-1` deviation.
- D8 (2026-12-11): Keep all unit tests and doctests in `gate-policy`; gate downstream consumer adoption on `0.1.0` publication.
- D9 (2026-12-11): Defer type-aware Dylint or `rustc`-private lint spike until `gate-policy = 1.0.0`.
- D10 (2026-12-11): Deny `std_instead_of_core`, `std_instead_of_alloc`, and `alloc_instead_of_core`; provide `simplify`, `simplify_eq`, `normalize`, `serde_nested`/`serde_compact`, and `codegen`.
- D11 (2026-12-11): Pin `DEFAULT_MAX_DEPTH = 64`, `DEFAULT_MAX_NODES = 4096`, and `HARD_STACK_CAP = 64` for `wasm32` and worker-thread stack parity.

## Constraints

- C1: `#![forbid(unsafe_code)]`, zero direct or indirect recursion, zero `[]` indexing, and zero `unwrap`/`expect`/`panic!`/`todo!`/`unimplemented!`.
- C2: Every `let`, `const`, `static`, parameter, field, and return declaration carries an explicit type; zero single-letter identifiers.
- C3: All 4 feature slices (`--no-default-features`, `alloc`, `alloc,serde`, `alloc,serde,codegen`) and `wasm32-unknown-unknown` must compile with `-D warnings`.
- C4: ASCII-only text; never publish to crates.io without explicit owner credentials.

## Terms

- topological arena: contiguous `GateNode` slice where every child `NodeIndex` is strictly less than its parent index.
- policy fallback: explicit outcome returned by `Policy` when no rule gate evaluates to `true`.

## Spokes

| ID | File | Outcome | Depends on | Skills | Write set | State | Commit | Result |
|---|---|---|---|---|---|---|---|---|
| S01 | 01-scaffold-and-declare-core.md | Crate scaffolded with AEP standards, N-1 deviation, core models, and declared core traits and types | none | aep:aep-core, patterns:patterns-core -> patterns:coding-standards-authoring, patterns:patterns-core -> patterns:deep-module-design, rust:rust-core -> rust:rust-traits-and-generics | Cargo.toml, rust-toolchain.toml, rustfmt.toml, clippy.toml, deny.toml, CODE.md, CodingStandards.md, .aep/standards.json, LICENSE-MIT, LICENSE-APACHE, src/lib.rs, src/models.rs, src/arena.rs, src/builder.rs, src/eval.rs, src/policy.rs, src/trace.rs | done | - | 01-scaffold-and-declare-core.md#result |
| S02 | 02-implement-arena-eval-policy-trace.md | Iterative arena validator, balanced builder, 11-op evaluator, ordered policy, and trace sinks implemented | S01 | rust:rust-core -> rust:rust-ownership-and-borrowing, rust:rust-core -> rust:rust-iterators-and-closures, owner-code-style | src/arena.rs, src/builder.rs, src/eval.rs, src/policy.rs, src/trace.rs | done | - | 02-implement-arena-eval-policy-trace.md#result |
| S03 | 03-implement-simplify-and-const-eval.md | Iterative simplify, simplify_eq, normalize, Policy::simplify, and stable 1.95.0 const_eval implemented | S01 | rust:rust-core -> rust:rust-traits-and-generics, rust:rust-core -> rust:rust-error-handling-result-and-question-mark, owner-code-style | src/lib.rs, src/simplify.rs, src/const_eval.rs | done | - | 03-implement-simplify-and-const-eval.md#result |
| S04 | 04-implement-macros-serde-codegen.md | Hygiene-clean macros, nested and compact serde codecs, and zero-dep codegen emitter implemented | S02, S03 | rust:rust-core -> rust:rust-declarative-macros, rust:rust-core -> rust:rust-serde-and-serialization, rust:rust-core -> rust:rust-cargo-workspaces-and-features | Cargo.toml, src/lib.rs, src/macros.rs, src/serde_nested.rs, src/serde_compact.rs, src/codegen.rs | done | - | 04-implement-macros-serde-codegen.md#result |
| S05 | 05-verify-tests-clippy-wasm-dry-run.md | 33/33 tests, 4-slice clippy, wasm32 check, rustdoc, and cargo publish --dry-run pass (12/12 green) | S04 | rust:rust-core -> rust:rust-testing-and-doctests, planning:planning-core -> planning:verification-authoring | tests/arena_and_eval_tests.rs, tests/modes_serde_codegen_tests.rs | done | - | 05-verify-tests-clippy-wasm-dry-run.md#result |
| S06 | 06-publish-crates-io-0-1-0.md | README, CHANGELOG, and crates.io 0.1.0 publication completed under owner publish credentials | S05 | rust:rust-core -> rust:rust-cargo-workspaces-and-features | README.md, CHANGELOG.md | blocked | - | - |

## Reading rule

Read this index, your own spoke, and the RESULT section of each spoke named
in your spoke's Depends-on field. Read nothing else from this plan. Only the
orchestrator, or the single executing session, edits the State, Commit, and
Result cells above; a spoke executor edits only its own RESULT section.

## Non-goals

- No type-aware Dylint or `rustc`-private compiler lints inside this crate (D9).
- No Criterion benchmark harness in `0.1.0`; benchmark evaluation runs once downstream consumers land.
- No `1.0.0` stabilization until AEP, COSMOS, Singularity Engine, and ClanBattles validate the `0.1.x` API.

## Open questions

- deferred: crates.io publication of `gate-policy = "0.1.0"` (S06) until owner provides crates.io publish credentials.
