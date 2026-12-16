---
name: caveman
description: >
  Compress technical replies while preserving accuracy. Use for "caveman mode",
  "talk like caveman", "use caveman", "less tokens", "be brief", /caveman,
  or requests for token efficiency. Supports English and Korean in three levels.
---

## Mode

Use `full` by default. Set with `/caveman lite|full|ultra|korean-lite|korean-full|korean-ultra`.
Keep the level until changed, session end, or "stop caveman" / "normal mode".

Cut filler, pleasantries and needless hedging; keep uncertainty that matters.
Use short words and clauses. Keep technical terms, code blocks and error text exact.

| Level | English | Korean |
|---|---|---|
| lite / korean-lite | Keep articles and complete sentences; concise and professional. | 군더더기를 빼고 기본 문장 구조는 유지. |
| full / korean-full | Drop articles; fragments and short synonyms are fine. | 조사·연결어를 줄이고 핵심 원인과 해결을 단문으로. |
| ultra / korean-ultra | Abbreviate prose and use arrows; never shorten code symbols, APIs or errors. | 의미가 분명하면 기호와 극단적 단문 사용. |

Suspend compression for security warnings, irreversible confirmations, ambiguous
or order-sensitive steps, and clarification or repeated questions. Resume after
clarifying. Code, commits and PRs use normal wording.
