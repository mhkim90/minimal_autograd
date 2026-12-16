---
name: opencode-delegate
description: Delegate approved work through OpenCode MCP. Use Terra by default, Luna only on explicit request, justified Sol/Astra implementers for harder work, and Astra expert for bounded read-only analysis.
---

# OpenCode Delegate

Use `mcp__opencode__opencode_run_async` for substantive execution, iteration and long tests; block only for known-short work. Don't delegate single commands or ambiguous design decisions.

## Boundary

No selectable `cwd`; explicit-cwd tools cannot escape the caller directory, including to `/tmp`. Approved contained checkouts (even other repositories) need no repeat approval. Containment grants no checkout, clone, edit or publication authority. A requested configured delegate may receive necessary in-scope source/diffs; destination changes, unconfigured services, out-of-scope private material, destructive acts and publication need separate authority.

Verify checkout and needed capabilities **inside the delegate** before edits; linked/common Git metadata may be inaccessible. No universal marker/hash test. If native `apply_patch` is absent, find a permitted existing shell editor and verify the authorized edit. No installs, probe writes or permission expansion.

- **Unavailable capability:** suspend affected edits. Reported absence isn't observed failure or denial; wrapper/prose/JSON isn't native proof. After terminal output and scoped state/diff checks, only the controller may start a fresh same-role session under unchanged authority, without re-approval. Preserve pending effects, provenance, history and limits; reverify capabilities. No blind replay or scope/model switch. Repeated unavailability stops for diagnosis.
- **Denied access:** stop affected work. Never relaunch to evade denial or copy/redirect Git metadata via git-dir, work-tree or symlinks. Only after metadata denial, the owner can separately authorize an independent clone: bind source/ref/revision, destination, task branch and scope/actions; preserve dirty originals and plan/P0 provenance; reverify capabilities. No automatic substitution.

Implementers only edit/test: no planning, review, staging, commit, publication, PRs or subdelegation. Permissions aren't authorization or a complete sandbox. Never access/expose secrets or credentials.

## Routes

- Standard and mechanical work: `agent="terra-implementer"`.
- Hard implementation, with justification: `agent="sol-implementer"` or `agent="astra-implementer"`.
- Explicitly requested Luna only: `agent="luna"`; never an implicit fallback.
- Hard question/blocker: fresh read-only `agent="astra-expert"`. Inspect only decision-relevant evidence; return findings, approach, acceptance gate and stop/go. Stop on missing evidence or no meaningful progress. No edits, publication, delegation, allocation resets or self-review.
- Explicitly approved whole phase: `agent="astra-orchestrator"` advises on plans/gates only. The external controller retains gates, independent review and publication; this is not caller authentication.
- Owner-requested configured default: omit `agent`, `model`, `variant`.

Named profiles pin model and high effort: omit model/variant on launches, continuations and forks. On selector rejection, conflicting overrides, reported role/model mismatch, fallback or broken lineage, stop the phase without substitution. Record requested route, job/session and observed model if available. Missing telemetry alone after a terminal response honoring the selector is not a mismatch.

Use expert preflight by risk. For phase approvals and finish review read [phase-gated-implementation](../phase-gated-implementation/SKILL.md); L3 requires the independent runtime reviewer (`codex-delegate` for Claude, `claude-delegate` for Codex), never an implementer or expert.

## Prompt

One self-contained phase/subphase per same-role session: outcome, plan, checkout/dirty state, allowed paths/actions, evidence (including meaningful pre-change signal), checks, acceptance/stop criteria, limits and authorized recovery. Expert: one question, relevant diff/test evidence and evidence needed to decide; verify read access only.

## Failures and bounded lifecycle

Fix routine typos, patches or fixtures within scope, acceptance and budget. Path typos aren't checkout drift; don't search out of scope. Broken fixtures aren't valid RED; preparation RED isn't implementation GREEN. End at acceptance. Escalate recurring blockers with evidence for a changed approach, expert help or owner direction.

Carry explicit shared limits, consumption and deadlines through session, role or stage changes, reload, recovery and review fixes. Stop at exhaustion. Only binding limits carry to successors; invent no caps or approval gates.

For approved Nsight profiling, the controller captures **and converts on the host**; the confined delegate analyzes verified report/SQLite outputs. Follow local profiling notes if available. Host conversion of a sandbox capture is not equivalent; never disable the sandbox or widen permissions.

## Waiting and reporting

Set checkpoints and maximum wait/synthesis time within any deadline. Track job/command IDs and status; distinguish runtime from controller/owner wait. Events can show progress without text; `running` only shows liveness.

Poll the same job to terminal and retrieve output before verdict, commit, publication, advancement or any authorized replacement. Never duplicate or silently abandon live/unknown work. Cancel only for a stated error, owner/controller stop or declared deadline procedure. At owner stop/hard deadline report pending resources, retrieval state and next decision.

Return changed files, commands/results, allocation history, lineage and blockers. Use authorized invocation/exit/readback evidence, never private logs or fabricated usage. Usage is observational; no quality gate or `usage_mcp`. Cross-repo delivery follows `skill-sync`; never distribute the Codex source-local skill. Claude uses the approved manifest. Use the repository-authorized GitHub route. Where MCP/app is required, never silently use `gh`; reviewers remain read-only.
