# Audit Procedure

Apply relevant checks; mark the rest not applicable.

## 1. State What the Plan Is Trying to Do

Identify the outcome, affected systems/users, phases, non-goals, success and rollback. Record gaps before inferring intent.

## 2. Check Scope and Non-Goals

Separate required work from follow-ups. Name what may change, what visible behavior must stay, and adjacent work to exclude. Flag scope wider than a testable vertical slice; drift must stay detectable.

## 3. Check Contracts

- Code/data: memory and element order, mutability, alias/view/copy, ownership/lifetime, concurrency, errors/partial failure, caller and serialized-data compatibility.
- Config/docs/migrations/operations/experiments: source of truth, idempotency, rollout, rollback, failure visibility, environment, permissions and comparison baseline.

Distinguish behavioral guarantees from bugs preserved temporarily by characterization tests for migration safety.

## 4. Check Slicing and Sequencing

Prefer coherent, independently checkable vertical phases. Verify dependencies, a validated result, and stop/rollback safety for later work. Bound coexistence to a thin adapter on one side. Preserve evidence later phases need. Name where each blocker first matters.

## 5. Map Claims to Enforcement

For each material claim, name the actual enforcement: test/command, build/type/schema/permission/config, review-only convention, manual observation, or none. Documentation is not executable enforcement; guardrails aren't a sandbox. Flag overclaims.

## 6. Check Gates and Exit Criteria

Require a right-reason red signal or pre-change observation where meaningful, green checks, falsifiable exit, stop and rollback/handoff on failure. Retry loops need meaningful progress/stop conditions; honor explicit task bounds. Require relevant commands, workloads, baselines and thresholds for success claims.

## 7. Check Downstream Coupling

Trace callers, adapters, tests/fixtures, docs, build/packaging/CI and monitoring/ops; report hidden consumers.

## 8. Check Decision Provenance

Distinguish owner decisions, repo evidence, author assumptions, audit recommendations and pending human decisions. Recommendations do not confer approval.
