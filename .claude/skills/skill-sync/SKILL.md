---
name: skill-sync
description: Safely prepare, validate, and deliver an approved shared-skill sync across explicitly named repositories. Use when Claude must add, update, compare, or reconcile selected skills in multiple repositories while preserving repository-local guidance and active worktrees.
---

# Skill Sync

Sync shared skills across explicitly named repositories; protect repository-local guidance and all active worktrees. Claude applicability is approved-manifest based. The Codex coordination skill is `opencode_mcp`-source-local: never copy `.codex/skills/skill-sync/` to targets or include it in a distribution manifest. Target-only drift and deletion safeguards are the same across runtimes.

## Inputs

Identify the authoritative source and discover targets anew; do not assume the current repository is the source.

For owner-scoped discovery such as `../`, list direct children only: canonical path, usable Git/non-Git/inaccessible or broken, and cached remote/base when available. No recursion, fetch, worktree inspection or creation. Confirm targets or exclusions before preflight and reconfirm list drift. This selects targets, not delivery authority.

## Preflight

Before target writes:

1. Verify all selected source paths and freeze the exact manifest at the named immutable revision.
2. Fetch confirmed targets; verify remote bases and evaluated revisions.
3. Compare the manifest and target-only files within selected skill folders. Missing target files are expected in ordinary sync; distinguish approved variants from unexplained drift. Never widen the manifest to pass.
4. Inspect active-worktree state only to preserve it and select task-owned isolated worktrees.
5. Identify expected changed paths and trusted validation commands. Stop on unexplained drift, ambiguous authority or unavailable required evidence.

## Delivery

- Use one isolated worktree/branch per target from its approved base; never checkout, reset, clean, stash or otherwise modify an active target worktree.
- Copy only approved manifest paths; stop on other changes. Preserve variants by meaning, not byte parity. Keep existing or required metadata (including approved Codex `agents/openai.yaml`); never invent Claude metadata or silently add paths.
- Never sync `AGENTS.md`, `CLAUDE.md`, `.opencode/`, application files or repository-specific guidance/skills without approval of those exact paths.
- Delete target-only content only with explicit exact-source-parity authority naming path and expected deletion; verify resulting parity. Neither copy it into the source nor silently retain it as an undocumented variant.
- Validate `git diff --check`, trusted `quick_validate.py` for each copied skill, relative links and exact manifest scope. Failed validation or unresolved required review blocks delivery; never substitute an untrusted target validator.
- Use local Git for local inspection and authorized local work; stage explicit paths only. Use the repository's authorized GitHub route (GitHub MCP/app or authenticated `gh`). A workflow specifically requiring GitHub MCP permits no silent fallback. Neither route grants publication authority or expands a read-only reviewer's permissions.

For source changes, follow [phase-gated-implementation](../phase-gated-implementation/SKILL.md) for planning, local work and PR gates. Pure copies skip source implementation, not target preflight. Local-only preparation ends unpublished: no remote branch or PR.

## Approval

One explicit delivery approval may group named copy, validation, commit, push and PR actions. Bind the source revision, destination, target/base, worktree/branch, payload, metadata and actions first. Names suffice; the controller resolves revisions. No repeat disclosure prompt for bound payloads. Source or local approval never covers target publication, readiness or merge.

For ordinary PRs follow the [owner boundaries](../phase-gated-implementation/SKILL.md#owner-boundaries) before readiness and expected-head merge. Neither approval implies the other; ask once for both when needed. Drift voids affected approval. Skills and policy are not docs-only exceptions.

### Qualified mechanical shared-skill bundle

For pure copying of shared skills from one already-merged source revision, freeze before any target write: stable bundle ID, exact portable manifest and content digests, every target/base and evaluated revision, task-owned worktree/branch, expected copy-only diff, applicability, trusted validation, exclusions and permitted actions.

Local adaptation, runtime-variant edits, unexplained target-only drift, missing/extra files, untrusted validation, application/configuration/generated changes or local guidance disqualify the shortcut. Preserve variants through the normal scoped route; never add an unlisted repository or infer deletion authority.

One explicit bundle delivery approval may cover listed copying, validation, explicit staging, commits, pushes, draft-PR create/update and administrative readiness. Readiness must be expressly included and still waits for validation/review eligibility. No merge, retry, adaptation, force-push, settings/protection changes, auto-merge, bypass, release or deployment is authorized.

Request one final bundle merge approval listing the stable ID and every repository, PR, expected head, base plus evaluated revision, checks/reviews and merge method. Merge sequentially, revalidating each binding immediately before expected-head merge. Drift, failure, eligibility regression, host rejection or uncertain outcome stops all remaining entries: report partial completion. Any remainder or retry needs fresh scoped authority; never silently narrow the bundle.

## Stop and report

Stop on ambiguous source, paths, targets or bases; unconfirmed lists; missing authority; or risk to active worktrees or protected guidance. Keep authority and actual PR-state evidence; no compulsory ledger.

Report source revision, manifest, per-target base/branch/PR, validation, approved variants, skipped/blocked targets and actual local/publication/readiness/merge state. Retrieve required terminal outputs before success; never duplicate live/unknown work. Report pending resources at owner stop/deadline. Restore the source's original branch when applicable; cleanup needs explicit authority.
