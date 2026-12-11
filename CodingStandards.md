# CodingStandards.md - gate-policy

See `CODE.md` for the binding conventions and recorded deviations of this repository.

## Core rules

1. `unsafe_code = "forbid"`; no `unwrap()`, `expect()`, `panic!`, `todo!`, or `unimplemented!`.
2. Zero direct or indirect recursion in any runtime, `const`, `simplify`, `serde`, or `codegen` path.
3. Explicit types on all `let`, `const`, `static`, parameter, field, and return declarations.
4. No single-letter identifiers and no unexplained abbreviations.
5. Flat inverted negative guards, one prerequisite per guard, followed by unindented operational work.
6. Idiomatic public Rust type naming (`Gate`, `GateNode`, `Policy`, `TraceSink`) per `CODE.md#public-cratesio-naming-deviation-d7`.
7. ASCII only; 4-space indentation; LF line endings; informative comments only; no emojis.
