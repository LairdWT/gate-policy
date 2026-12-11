//! Benchmark comparing a 256-variant `match`, a balanced 256-leaf `Gate`, and lowered codegen.

use core::fmt::{self, Write as _};
use core::hint::black_box;
use core::time::Duration;
use std::io::{self, Write as _};
use std::process::ExitCode;
use std::time::Instant;

use gate_policy::{
    DEFAULT_MAX_CODEGEN_BYTES, GateBuilder, GateCodegenLeaf, GateError, NodeIndex, OwnedGate,
    emit_gate_expr,
};
use serde as _;
use serde_json as _;

/// Number of warmup passes over all 256 fault variants before timing.
const WARMUP_ROUNDS: usize = 256;

/// Number of timed passes over all 256 fault variants per implementation.
const MEASURE_ROUNDS: usize = 4_000;

/// Total number of fault variants covered by the benchmark.
const FAULT_COUNT: usize = 256;

/// Number of variants in each half of the balanced 256-case split.
const HALF_COUNT: usize = 128;

/// Failure returned during benchmark setup, verification, or reporting.
#[derive(Debug)]
enum BenchError {
    /// Arena construction, evaluation, or codegen error from `gate-policy`.
    Gate(GateError),
    /// Output formatting error.
    Format,
    /// Standard I/O error writing the summary.
    Io(io::Error),
    /// Verification mismatch or invariant failure.
    Invariant(&'static str),
}

impl fmt::Display for BenchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gate(error) => write!(formatter, "gate error: {error}"),
            Self::Format => formatter.write_str("report formatting error"),
            Self::Io(error) => write!(formatter, "i/o error: {error}"),
            Self::Invariant(message) => write!(formatter, "invariant error: {message}"),
        }
    }
}

impl From<GateError> for BenchError {
    fn from(error: GateError) -> Self {
        Self::Gate(error)
    }
}

impl From<io::Error> for BenchError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// Generates the 256-variant `Fault` enum, variant tables, and handwritten `match` classifier.
macro_rules! define_fault_catalog {
    ($(($retryable:ident, $blocked:ident)),* $(,)?) => {
        /// 256-variant error classification evaluated by the retry policy benchmark.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Fault {
            $(
                #[doc = concat!("Retryable fault variant `", stringify!($retryable), "`.")]
                $retryable,
                #[doc = concat!("Blocked fault variant `", stringify!($blocked), "`.")]
                $blocked,
            )*
        }

        impl Fault {
            /// Returns the exact Rust variant identifier for `codegen` leaf emission.
            #[inline]
            const fn variant_name(self) -> &'static str {
                match self {
                    $(
                        Self::$retryable => stringify!($retryable),
                        Self::$blocked => stringify!($blocked),
                    )*
                }
            }
        }

        /// All 256 [`Fault`] variants in declaration order.
        const ALL_FAULTS: [Fault; FAULT_COUNT] = [
            $(Fault::$retryable, Fault::$blocked,)*
        ];

        /// All 128 retryable [`Fault`] variants.
        const RETRYABLE_FAULTS: [Fault; HALF_COUNT] = [
            $(Fault::$retryable,)*
        ];

        /// All 128 non-retryable [`Fault`] variants.
        const BLOCKED_FAULTS: [Fault; HALF_COUNT] = [
            $(Fault::$blocked,)*
        ];

        /// Evaluates the handwritten 256-variant `match` retry check.
        #[inline(never)]
        fn eval_handwritten_match(context: RetryContext) -> bool {
            match context.fault {
                $(Fault::$retryable => true,)*
                $(Fault::$blocked => false,)*
            }
        }
    };
}

define_fault_catalog!(
    (Id000, Id001),
    (Id002, Id003),
    (Id004, Id005),
    (Id006, Id007),
    (Id008, Id009),
    (Id010, Id011),
    (Id012, Id013),
    (Id014, Id015),
    (Id016, Id017),
    (Id018, Id019),
    (Id020, Id021),
    (Id022, Id023),
    (Id024, Id025),
    (Id026, Id027),
    (Id028, Id029),
    (Id030, Id031),
    (Id032, Id033),
    (Id034, Id035),
    (Id036, Id037),
    (Id038, Id039),
    (Id040, Id041),
    (Id042, Id043),
    (Id044, Id045),
    (Id046, Id047),
    (Id048, Id049),
    (Id050, Id051),
    (Id052, Id053),
    (Id054, Id055),
    (Id056, Id057),
    (Id058, Id059),
    (Id060, Id061),
    (Id062, Id063),
    (Id064, Id065),
    (Id066, Id067),
    (Id068, Id069),
    (Id070, Id071),
    (Id072, Id073),
    (Id074, Id075),
    (Id076, Id077),
    (Id078, Id079),
    (Id080, Id081),
    (Id082, Id083),
    (Id084, Id085),
    (Id086, Id087),
    (Id088, Id089),
    (Id090, Id091),
    (Id092, Id093),
    (Id094, Id095),
    (Id096, Id097),
    (Id098, Id099),
    (Id100, Id101),
    (Id102, Id103),
    (Id104, Id105),
    (Id106, Id107),
    (Id108, Id109),
    (Id110, Id111),
    (Id112, Id113),
    (Id114, Id115),
    (Id116, Id117),
    (Id118, Id119),
    (Id120, Id121),
    (Id122, Id123),
    (Id124, Id125),
    (Id126, Id127),
    (Id128, Id129),
    (Id130, Id131),
    (Id132, Id133),
    (Id134, Id135),
    (Id136, Id137),
    (Id138, Id139),
    (Id140, Id141),
    (Id142, Id143),
    (Id144, Id145),
    (Id146, Id147),
    (Id148, Id149),
    (Id150, Id151),
    (Id152, Id153),
    (Id154, Id155),
    (Id156, Id157),
    (Id158, Id159),
    (Id160, Id161),
    (Id162, Id163),
    (Id164, Id165),
    (Id166, Id167),
    (Id168, Id169),
    (Id170, Id171),
    (Id172, Id173),
    (Id174, Id175),
    (Id176, Id177),
    (Id178, Id179),
    (Id180, Id181),
    (Id182, Id183),
    (Id184, Id185),
    (Id186, Id187),
    (Id188, Id189),
    (Id190, Id191),
    (Id192, Id193),
    (Id194, Id195),
    (Id196, Id197),
    (Id198, Id199),
    (Id200, Id201),
    (Id202, Id203),
    (Id204, Id205),
    (Id206, Id207),
    (Id208, Id209),
    (Id210, Id211),
    (Id212, Id213),
    (Id214, Id215),
    (Id216, Id217),
    (Id218, Id219),
    (Id220, Id221),
    (Id222, Id223),
    (Id224, Id225),
    (Id226, Id227),
    (Id228, Id229),
    (Id230, Id231),
    (Id232, Id233),
    (Id234, Id235),
    (Id236, Id237),
    (Id238, Id239),
    (Id240, Id241),
    (Id242, Id243),
    (Id244, Id245),
    (Id246, Id247),
    (Id248, Id249),
    (Id250, Id251),
    (Id252, Id253),
    (Id254, Id255),
);

/// Evaluation context passed to all three retry policy implementations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RetryContext {
    /// Active failure variant being classified.
    fault: Fault,
}

impl RetryContext {
    /// Returns `true` when the active fault equals `target`.
    #[inline]
    fn is_fault(self, target: Fault) -> bool {
        self.fault == target
    }
}

/// Symbolic leaf predicate selecting one specific [`Fault`] variant inside a [`Gate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RetryLeaf {
    /// Evaluates `context.is_fault(target)`.
    IsFault(Fault),
}

impl GateCodegenLeaf for RetryLeaf {
    fn emit_expr(&self, input_ident: &str, output: &mut String) -> fmt::Result {
        match *self {
            Self::IsFault(target) => {
                output.push_str(input_ident);
                output.push_str(".is_fault(Fault::");
                output.push_str(target.variant_name());
                output.push(')');
                Ok(())
            }
        }
    }
}

/// Defines a 16-leaf `||` helper matching a `GateBuilder::any` subtree emitted by `emit_gate_expr`.
macro_rules! define_or_group_fn {
    (
        $fn_name:ident,
        $v00:ident, $v01:ident, $v02:ident, $v03:ident,
        $v04:ident, $v05:ident, $v06:ident, $v07:ident,
        $v08:ident, $v09:ident, $v10:ident, $v11:ident,
        $v12:ident, $v13:ident, $v14:ident, $v15:ident
    ) => {
        #[doc = concat!("Lowered 16-leaf disjunction group `", stringify!($fn_name), "`.")]
        #[inline]
        fn $fn_name(context: RetryContext) -> bool {
            context.is_fault(Fault::$v00)
                || context.is_fault(Fault::$v01)
                || context.is_fault(Fault::$v02)
                || context.is_fault(Fault::$v03)
                || context.is_fault(Fault::$v04)
                || context.is_fault(Fault::$v05)
                || context.is_fault(Fault::$v06)
                || context.is_fault(Fault::$v07)
                || context.is_fault(Fault::$v08)
                || context.is_fault(Fault::$v09)
                || context.is_fault(Fault::$v10)
                || context.is_fault(Fault::$v11)
                || context.is_fault(Fault::$v12)
                || context.is_fault(Fault::$v13)
                || context.is_fault(Fault::$v14)
                || context.is_fault(Fault::$v15)
        }
    };
}

define_or_group_fn!(
    lowered_blocked_group_0,
    Id001,
    Id003,
    Id005,
    Id007,
    Id009,
    Id011,
    Id013,
    Id015,
    Id017,
    Id019,
    Id021,
    Id023,
    Id025,
    Id027,
    Id029,
    Id031
);
define_or_group_fn!(
    lowered_blocked_group_1,
    Id033,
    Id035,
    Id037,
    Id039,
    Id041,
    Id043,
    Id045,
    Id047,
    Id049,
    Id051,
    Id053,
    Id055,
    Id057,
    Id059,
    Id061,
    Id063
);
define_or_group_fn!(
    lowered_blocked_group_2,
    Id065,
    Id067,
    Id069,
    Id071,
    Id073,
    Id075,
    Id077,
    Id079,
    Id081,
    Id083,
    Id085,
    Id087,
    Id089,
    Id091,
    Id093,
    Id095
);
define_or_group_fn!(
    lowered_blocked_group_3,
    Id097,
    Id099,
    Id101,
    Id103,
    Id105,
    Id107,
    Id109,
    Id111,
    Id113,
    Id115,
    Id117,
    Id119,
    Id121,
    Id123,
    Id125,
    Id127
);
define_or_group_fn!(
    lowered_blocked_group_4,
    Id129,
    Id131,
    Id133,
    Id135,
    Id137,
    Id139,
    Id141,
    Id143,
    Id145,
    Id147,
    Id149,
    Id151,
    Id153,
    Id155,
    Id157,
    Id159
);
define_or_group_fn!(
    lowered_blocked_group_5,
    Id161,
    Id163,
    Id165,
    Id167,
    Id169,
    Id171,
    Id173,
    Id175,
    Id177,
    Id179,
    Id181,
    Id183,
    Id185,
    Id187,
    Id189,
    Id191
);
define_or_group_fn!(
    lowered_blocked_group_6,
    Id193,
    Id195,
    Id197,
    Id199,
    Id201,
    Id203,
    Id205,
    Id207,
    Id209,
    Id211,
    Id213,
    Id215,
    Id217,
    Id219,
    Id221,
    Id223
);
define_or_group_fn!(
    lowered_blocked_group_7,
    Id225,
    Id227,
    Id229,
    Id231,
    Id233,
    Id235,
    Id237,
    Id239,
    Id241,
    Id243,
    Id245,
    Id247,
    Id249,
    Id251,
    Id253,
    Id255
);

define_or_group_fn!(
    lowered_retryable_group_0,
    Id000,
    Id002,
    Id004,
    Id006,
    Id008,
    Id010,
    Id012,
    Id014,
    Id016,
    Id018,
    Id020,
    Id022,
    Id024,
    Id026,
    Id028,
    Id030
);
define_or_group_fn!(
    lowered_retryable_group_1,
    Id032,
    Id034,
    Id036,
    Id038,
    Id040,
    Id042,
    Id044,
    Id046,
    Id048,
    Id050,
    Id052,
    Id054,
    Id056,
    Id058,
    Id060,
    Id062
);
define_or_group_fn!(
    lowered_retryable_group_2,
    Id064,
    Id066,
    Id068,
    Id070,
    Id072,
    Id074,
    Id076,
    Id078,
    Id080,
    Id082,
    Id084,
    Id086,
    Id088,
    Id090,
    Id092,
    Id094
);
define_or_group_fn!(
    lowered_retryable_group_3,
    Id096,
    Id098,
    Id100,
    Id102,
    Id104,
    Id106,
    Id108,
    Id110,
    Id112,
    Id114,
    Id116,
    Id118,
    Id120,
    Id122,
    Id124,
    Id126
);
define_or_group_fn!(
    lowered_retryable_group_4,
    Id128,
    Id130,
    Id132,
    Id134,
    Id136,
    Id138,
    Id140,
    Id142,
    Id144,
    Id146,
    Id148,
    Id150,
    Id152,
    Id154,
    Id156,
    Id158
);
define_or_group_fn!(
    lowered_retryable_group_5,
    Id160,
    Id162,
    Id164,
    Id166,
    Id168,
    Id170,
    Id172,
    Id174,
    Id176,
    Id178,
    Id180,
    Id182,
    Id184,
    Id186,
    Id188,
    Id190
);
define_or_group_fn!(
    lowered_retryable_group_6,
    Id192,
    Id194,
    Id196,
    Id198,
    Id200,
    Id202,
    Id204,
    Id206,
    Id208,
    Id210,
    Id212,
    Id214,
    Id216,
    Id218,
    Id220,
    Id222
);
define_or_group_fn!(
    lowered_retryable_group_7,
    Id224,
    Id226,
    Id228,
    Id230,
    Id232,
    Id234,
    Id236,
    Id238,
    Id240,
    Id242,
    Id244,
    Id246,
    Id248,
    Id250,
    Id252,
    Id254
);

/// Evaluates the `emit_gate_expr`-lowered Rust boolean expression for the 256-leaf gate.
#[inline(never)]
fn eval_codegen_lowered(context: RetryContext) -> bool {
    let any_blocked: bool = lowered_blocked_group_0(context)
        || lowered_blocked_group_1(context)
        || lowered_blocked_group_2(context)
        || lowered_blocked_group_3(context)
        || lowered_blocked_group_4(context)
        || lowered_blocked_group_5(context)
        || lowered_blocked_group_6(context)
        || lowered_blocked_group_7(context);
    let any_retryable: bool = lowered_retryable_group_0(context)
        || lowered_retryable_group_1(context)
        || lowered_retryable_group_2(context)
        || lowered_retryable_group_3(context)
        || lowered_retryable_group_4(context)
        || lowered_retryable_group_5(context)
        || lowered_retryable_group_6(context)
        || lowered_retryable_group_7(context);
    !any_blocked && any_retryable
}

/// Evaluates the runtime 256-leaf [`OwnedGate`] against `context`.
#[inline(never)]
fn eval_runtime_gate(
    gate: &OwnedGate<RetryLeaf>,
    context: RetryContext,
) -> Result<bool, GateError> {
    gate.evaluate(|leaf: &RetryLeaf| -> bool {
        match *leaf {
            RetryLeaf::IsFault(target) => context.is_fault(target),
        }
    })
}

/// Builds a balanced 256-leaf retry policy [`OwnedGate`] using `any`, `and`, and `not`.
fn build_retry_gate() -> Result<OwnedGate<RetryLeaf>, BenchError> {
    let mut builder: GateBuilder<RetryLeaf> = GateBuilder::new();
    let mut blocked_leaves: Vec<NodeIndex> = Vec::with_capacity(HALF_COUNT);
    for fault in BLOCKED_FAULTS {
        let leaf_node: NodeIndex = builder.leaf(RetryLeaf::IsFault(fault))?;
        blocked_leaves.push(leaf_node);
    }

    let mut retryable_leaves: Vec<NodeIndex> = Vec::with_capacity(HALF_COUNT);
    for fault in RETRYABLE_FAULTS {
        let leaf_node: NodeIndex = builder.leaf(RetryLeaf::IsFault(fault))?;
        retryable_leaves.push(leaf_node);
    }

    let any_blocked: NodeIndex = builder.any(blocked_leaves.as_slice())?;
    let not_blocked: NodeIndex = builder.not(any_blocked)?;
    let any_retryable: NodeIndex = builder.any(retryable_leaves.as_slice())?;
    let root: NodeIndex = builder.and(not_blocked, any_retryable)?;
    let gate: OwnedGate<RetryLeaf> = builder.build(root)?;
    Ok(gate)
}

/// Builds the 256 benchmark input contexts covering every [`Fault`] variant.
fn build_contexts() -> Vec<RetryContext> {
    let mut contexts: Vec<RetryContext> = Vec::with_capacity(FAULT_COUNT);
    for fault in ALL_FAULTS {
        contexts.push(RetryContext { fault });
    }
    contexts
}

/// Verifies `emit_gate_expr` output and exact 256-case equivalence across all three evaluators.
fn verify_all_cases(
    gate: &OwnedGate<RetryLeaf>,
    contexts: &[RetryContext],
) -> Result<usize, BenchError> {
    let emitted: String = emit_gate_expr(gate, "context")?;
    if emitted.is_empty() || emitted.len() > DEFAULT_MAX_CODEGEN_BYTES {
        return Err(BenchError::Invariant(
            "emitted codegen length out of bounds",
        ));
    }
    for fault in ALL_FAULTS {
        if !emitted.contains(fault.variant_name()) {
            return Err(BenchError::Invariant(
                "emitted codegen missing fault variant",
            ));
        }
    }

    let mut retryable_count: usize = 0;
    for context in contexts {
        let match_result: bool = eval_handwritten_match(*context);
        let gate_result: bool = eval_runtime_gate(gate, *context)?;
        let codegen_result: bool = eval_codegen_lowered(*context);
        if match_result != gate_result || match_result != codegen_result {
            return Err(BenchError::Invariant(
                "evaluator output mismatch across 256 cases",
            ));
        }
        if match_result {
            retryable_count = retryable_count
                .checked_add(1)
                .ok_or(BenchError::Invariant("retryable counter overflow"))?;
        }
    }
    if retryable_count != HALF_COUNT {
        return Err(BenchError::Invariant("unexpected retryable case count"));
    }
    Ok(emitted.len())
}

/// Runs warmup and timed iterations for a single evaluator closure and returns timing summary.
fn measure_evaluator<EvalFn>(
    label: &'static str,
    contexts: &[RetryContext],
    mut evaluate: EvalFn,
) -> Result<BenchSummary, BenchError>
where
    EvalFn: FnMut(RetryContext) -> Result<bool, GateError>,
{
    let mut warmup_hits: u64 = 0;
    for _round in 0..WARMUP_ROUNDS {
        for context in contexts {
            let outcome: bool = evaluate(black_box(*context))?;
            if outcome {
                warmup_hits = warmup_hits
                    .checked_add(1)
                    .ok_or(BenchError::Invariant("warmup counter overflow"))?;
            }
        }
    }
    let _warmup_guard: u64 = black_box(warmup_hits);

    let start: Instant = Instant::now();
    let mut measure_hits: u64 = 0;
    for _round in 0..MEASURE_ROUNDS {
        for context in contexts {
            let outcome: bool = evaluate(black_box(*context))?;
            if outcome {
                measure_hits = measure_hits
                    .checked_add(1)
                    .ok_or(BenchError::Invariant("measure counter overflow"))?;
            }
        }
    }
    let elapsed: Duration = start.elapsed();
    let final_hits: u64 = black_box(measure_hits);
    let total_ops_usize: usize = MEASURE_ROUNDS
        .checked_mul(contexts.len())
        .ok_or(BenchError::Invariant("total operation count overflow"))?;
    let total_ops: u128 = u128::try_from(total_ops_usize)
        .map_err(|_error| BenchError::Invariant("total operation u128 conversion failed"))?;

    Ok(BenchSummary { label, elapsed, total_ops, true_hits: final_hits })
}

/// Measured timing summary for one benchmark candidate.
#[derive(Clone, Copy, Debug)]
struct BenchSummary {
    /// Human-readable candidate label.
    label: &'static str,
    /// Total elapsed wall time across all timed operations.
    elapsed: Duration,
    /// Total number of evaluated operations.
    total_ops: u128,
    /// Total `true` evaluations accumulated to inhibit dead-code elimination.
    true_hits: u64,
}

/// Appends one formatted benchmark row with integer and tenths-of-nanosecond precision.
fn append_summary_row(report: &mut String, summary: BenchSummary) -> Result<(), BenchError> {
    let elapsed_ns: u128 = summary.elapsed.as_nanos();
    let whole_ns: u128 = elapsed_ns
        .checked_div(summary.total_ops)
        .ok_or(BenchError::Invariant("zero operation count"))?;
    let rem_ns: u128 = elapsed_ns
        .checked_rem(summary.total_ops)
        .ok_or(BenchError::Invariant("zero operation count"))?;
    let tenths_ns: u128 = rem_ns
        .checked_mul(10)
        .and_then(|scaled| scaled.checked_div(summary.total_ops))
        .ok_or(BenchError::Invariant("tenths scaling overflow"))?;
    let elapsed_us: u128 = summary.elapsed.as_micros();

    writeln!(
        report,
        "{:<24} | {:>10} ops | {:>10} us | {:>6}.{:<1} ns/op | hits={}",
        summary.label, summary.total_ops, elapsed_us, whole_ns, tenths_ns, summary.true_hits
    )
    .map_err(|_error| BenchError::Format)
}

/// Executes verification and all three timed benchmark passes, returning the text report.
fn run_benchmark() -> Result<String, BenchError> {
    let gate: OwnedGate<RetryLeaf> = build_retry_gate()?;
    let contexts: Vec<RetryContext> = build_contexts();
    let emitted_bytes: usize = verify_all_cases(&gate, contexts.as_slice())?;

    let match_summary: BenchSummary = measure_evaluator(
        "handwritten_match_256",
        contexts.as_slice(),
        |context: RetryContext| -> Result<bool, GateError> { Ok(eval_handwritten_match(context)) },
    )?;
    let gate_summary: BenchSummary = measure_evaluator(
        "gate_arena_eval_256",
        contexts.as_slice(),
        |context: RetryContext| -> Result<bool, GateError> { eval_runtime_gate(&gate, context) },
    )?;
    let codegen_summary: BenchSummary = measure_evaluator(
        "codegen_lowered_256",
        contexts.as_slice(),
        |context: RetryContext| -> Result<bool, GateError> { Ok(eval_codegen_lowered(context)) },
    )?;

    let mut report: String = String::new();
    writeln!(
        &mut report,
        "retry_policy_256: verified 256/256 cases (nodes={}, depth={}, codegen_bytes={})",
        gate.nodes().len(),
        gate.depth(),
        emitted_bytes
    )
    .map_err(|_error| BenchError::Format)?;
    append_summary_row(&mut report, match_summary)?;
    append_summary_row(&mut report, gate_summary)?;
    append_summary_row(&mut report, codegen_summary)?;
    Ok(report)
}

/// Entry point writing benchmark results to `stdout` without invoking `print!` or `exit`.
fn main() -> ExitCode {
    match run_benchmark() {
        Ok(report) => {
            let mut stdout: io::Stdout = io::stdout();
            match stdout.write_all(report.as_bytes()) {
                Ok(()) => ExitCode::SUCCESS,
                Err(_error) => ExitCode::FAILURE,
            }
        }
        Err(error) => {
            let mut message: String = String::new();
            let _formatted: fmt::Result = writeln!(&mut message, "benchmark failed: {error}");
            let mut stderr: io::Stderr = io::stderr();
            let _written: io::Result<()> = stderr.write_all(message.as_bytes());
            ExitCode::FAILURE
        }
    }
}
