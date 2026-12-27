# Repository checks

## Behavior changes

1. Reuse a failure or extend a case for the smallest gap. Confirm red. If impractical,
   explain and cover before completion.
2. Make the minimum fix, rerun focused tests and affected integrations. Each layer
   needs a distinct risk. Reserve end-to-end tests for changed critical flows.
3. Preserve gates, acceptance criteria and boundary oracles (numerics, parsers, security,
   concurrency, determinism, resources). Never weaken assertions or defer regressions.

Test observable contracts. Avoid per-helper, implementation and dependency tests.
Reuse fixtures and harnesses. Simplify costly setup and report gaps. Static checks
suffice for prose, formatting and behavior-preserving renames. During the inner loop
use broad gates, formatting and linting only to diagnose failures.

## Milestones

One user or scientific workflow spans all its crates, CLI and runtime.
Reuse passing checks across reports, docs and commits. Repeat or broaden only for
invalidated evidence, failures, unresolved risk or required gates. Justify workspace
escalation. Report exact failures and unavailable commands without claiming equivalence.

Review the diff and status at each verified milestone. Commit only when the user
explicitly requests it, including during stabilization. No helper commits, ledgers,
status or handoff files. After 30 active minutes without production progress,
explain and simplify. Give brief updates during expected gates instead.

## Identity

Preserve integrity checks. Before hashing identify the contract or consumer requiring
exact bytes and failure prevented. Reuse digests. Compare scientific values directly.
Cite commit SHAs only for exact revisions, never to describe local changes.

## Delegation

Work alone unless requested or independent parts of a large task shorten the critical path.
Avoid routine delegation and review cycles. Before optional independent review state the high-risk
security, unsafe-code, concurrency, parser, numerical or breaking-API concern.

## Major stabilization

Once per 3–5 related workflows, phase/workstream exit or requested merge, release,
publication or formal handoff. Helpers, reviews, commits, shared edits, routes and
routine reports do not qualify.

Refactor without behavior changes. Confirm formatting and affected checks. Run core
gates once plus affected features. Resume interrupted gates individually. Fix findings,
review `git diff`, `git diff --check` and `git status --short`.

## Core major-checkpoint gates

```bash
cargo +1.99.0 fmt --all --check
cargo +1.99.0 clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo +1.99.0 nextest run --locked --workspace --all-features
cargo +1.99.0 test --locked --workspace --doc --all-features
cargo +1.99.0 check --locked --workspace --no-default-features
```

## Specialized gates

Only for affected boundaries, concrete regressions/threats, explicit requests or applicable
phase/release checkpoints. Includes RSS, sanitizers, microbenchmarks and cross-target checks.
[Profiling](profiling_plan.md) requires a meaningful workload, oracle and performance question.
See [reviewed advisory exceptions](dependency_advisories.md) for dependency checks.

```bash
cargo +1.99.0 test --locked --package marklab --features wsi,cli --test wsi_integration
cargo audit
cargo deny check advisories licenses bans sources
cargo machete
cargo package --locked --workspace
cargo +nightly fuzz check
env MARKLAB_BENCH_PROFILE=smoke cargo +1.99.0 bench --locked --workspace --all-features -- --quick
cargo +1.99.0 test --locked --package marklab --no-default-features --features dhat-heap --lib dhat_ -- --test-threads=1
```

## Phase or release matrix

Run this full matrix only at phase or release checkpoints. Only all-features and CLI-only
require warning-free Clippy. Serialize CLI suites sharing `target/debug/marklab`.

```bash
cargo +1.99.0 check --locked --workspace --all-targets
cargo +1.99.0 check --locked --workspace --all-targets --no-default-features
cargo +1.99.0 check --locked --workspace --all-targets --all-features
cargo +1.99.0 check --locked --workspace --all-targets --no-default-features --features csv
cargo +1.99.0 check --locked --workspace --all-targets --no-default-features --features parquet
cargo +1.99.0 check --locked --workspace --all-targets --no-default-features --features cli
cargo +1.99.0 check --locked --workspace --all-targets --no-default-features --features wsi
cargo +1.99.0 check --locked --workspace --all-targets --no-default-features --features wsi,cli
cargo +1.99.0 clippy --locked --workspace --all-targets --no-default-features --features cli -- -D warnings
```
