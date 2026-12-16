# Output Format

## 1. Artifact

Identity, audited revision, content source, authoritative related artifacts and freshness caveat.

## 2. What the Plan Does

Outcome, phases, success condition and non-goals.

## 3. Load-Bearing Strengths

Only strengths that materially improve executability or safety.

## 4. Findings

Severity order. For each: severity, evidence, affected phase, failure mode, smallest repair and disposition.

## 5. Sequencing and Contract Repairs

Minimal corrected ordering and unresolved contract decisions; no full rewrite.

## 6. Phase-Gate Handoff

### Audit verdict

`ready`, `ready-with-manual-gates`, or `blocked`.

### Global controls

The plan's approved non-goals, unresolved human decisions, characterized but unguaranteed behavior, enforcement gaps and plan-specific stale-audit triggers.

### Per-phase handoff

- Phase ID/title, dependencies and preconditions.
- Candidate scope globs: draft, already approved in plan, or unavailable.
- Red gate and expected right-reason failure; green validation and exit criteria.
- Candidate initial risk level and evidence.
- Stop rules and any explicit attempt bound; if absent, say none specified.
- Downstream consumers, pre-phase blockers and required manual decisions.

## 7. Owner Decisions Required

Only unresolved decisions materially affecting scope, contracts, sequencing, gates or safety. End by stating that candidate boundaries and recommendations remain unapproved without explicit owner approval.
