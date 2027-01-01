# Changelog

All notable changes to this project are listed here. Versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `graduate check-context`: lists how newer traces differ from the certified ones (system
  prompt, tools, skills, input length), or compares two runs of the same conversations.
  `certify` writes `context.json` and warns when a rerun sees different context.
- `--preset langsmith`: LangSmith run exports, grouped into conversations by thread.

## [0.2.3] - 2026-11-04

### Added
- `certify --level {args,tools,decision}` (default `args`): what counts as agreement. The card
  prints the observed disagreement at all three levels per slice.
- `--ignore-tools a,b` leaves auxiliary tools out of the comparison on both sides;
  `--primary-tool X` compares only the calls to X when the reference calls it. The card lists
  both.
- Per-turn `agent_node`, `system` and `tools` on `Call` (multi-agent traces); slices use the
  turn's node. The `openai` preset reads them from an assistant message, and reads `session_id`
  (else `id`).
- The reference's noise is measured once per reference and traces and cached
  (`~/.cache/graduate/reference-noise`, or `--reference-noise-cache`); every candidate run on the
  same traces reuses it, and the card names the cache.
- A diagnostic table by the reference's action, beside the router table, in `card.md` and
  `card.json` (`by_reference_action`).
- Ingest presets for trace stores: `otel-genai` (OpenTelemetry GenAI spans: Google ADK including
  its legacy `call_llm` spans, Cloud Trace, Langfuse, Phoenix, Datadog; one conversation per
  agent, with its usage) and `mlflow` (MLflow traces, e.g. from Databricks; the shape of the
  inputs is sniffed: OpenAI chat, OTel parts or Gemini). A trace whose content capture is off or
  redacted is refused with that reason.
- An ingest completeness block at the top of the card: conversations without a system prompt or
  tool list, tool calls without a result, redacted or empty inputs, a logged input much longer
  than the replayed prompt (missing context), a tool list over 3x the tools ever called, and
  exact and near-duplicate conversations.
- Conversations that repeat an earlier one exactly are dropped before certification (a repeat
  counts the same evidence twice); `--keep-duplicates` keeps them. Near-duplicates are counted,
  not dropped.

- `proposals.jsonl` records each answer's latency and usage; the card gives P50 and P95
  latency and tokens per call beside the reference's logged tokens, labelled "replay endpoint,
  not production".
- The reasoning policy on the card: reasoning is never scored; the reference's reasoning from
  earlier turns is replayed only with `--carry-reasoning`, and never at the re-asked turn;
  candidate reasoning tokens are counted.
- When every slice is held by reference noise, the card suggests `--level tools` and says why.
- README: a table of hosted endpoints (Databricks, Vertex AI, Azure OpenAI and others) and a
  Databricks recipe.

### Fixed
- The assistant's tool-call ids are kept through ingest and replay; an id is made up only for a
  call logged without one, and the tool result that answers it gets the same id (before, every
  call got a new `call_n` id while tool results kept the originals, which strict servers reject).
- Provider fields on a tool call (e.g. Gemini's `extra_content.google.thought_signature`, which
  Vertex requires on replay) are kept on `ToolCall.extra` and sent back unchanged.
- A reply whose `content` is a list of blocks is read as its text blocks; reasoning blocks are
  dropped.
- Requests are retried with exponential backoff on 429, 500, 502, 503 and 504 (6 attempts,
  honouring `Retry-After`).

## [0.2.2] - 2026-10-25

### Added
- Published on PyPI: `pip install graduate`. Releases are built and
  uploaded by `.github/workflows/release.yml` with Trusted Publishing.
- Documentation on Read the Docs, https://graduate.readthedocs.io/, linked from the PyPI page
  (`Documentation` URL, README badges); the docs link back to PyPI and GitHub.

### Changed
- README rewritten shorter, with a logo, a table of what the card says and what to do, a commands
  table and a BibTeX citation; install from a clone first. The details moved to two new
  documentation pages: the guide and "Run on a laptop" (corrected: a 4B model does not fit in
  8 GB; keep Ollama's keep-alive during a run and `ollama stop` after it; Qwen3.5 has no tag
  without thinking; Graduate asks at temperature 0). `examples/README.md` points there.
- Report card: the table shows "decision only (wording unchecked)" and "held: reference noise"
  where they apply, not "-".
- README: starting the Ollama server, exact model tags, laptop settings and measured speeds, and
  how to compare two candidates' cards.
- README: install into a virtual environment, or from a clone before the PyPI release; laptop
  memory (a 4B model is at the limit of 8 GB), disk, keep-alive and thinking models; both cards
  of a comparison must cover the same conversations.
- Report card: a `counted` column (the calls the test uses, inside the per-conversation cap);
  `detect` reads "-" under 3 conversations instead of a value above 1. `certify` says how many
  cached answers it reuses, and a stopped run leaves `card.md` saying so (the previous card is
  kept as `previous-card.md`). CI also tests Python 3.14.
- Report card: a high disagreement rate on too few conversations says so instead of "not
  significantly above alpha". The claim-b card says what h_T is.
- `--concurrency` help suggests 1 on a laptop. The site says how sessions are split without
  timestamps. REFERENCES lists the harmony format.

## [0.2.1] - 2026-10-24

Fixes from a new-user walkthrough of `compare` and `claim-b`.

- `compare`: `success` must be `true`/`false` or `0`/`1`. A string such as `"yes"` or `"false"`
  used to count as true; it now stops with an error naming the file and line. Rows without
  `task_id` and `success`, or two files with no task in common, stop with an error instead of
  "no paired tasks" and a successful exit.
- `compare`: "worse than the margin" when the lower bound on the regret (the same finite-sample
  bound, other side) is above the margin, so a clearly worse candidate is no longer "cannot be
  decided". The verdict that read "not non-inferior" now reads "non-inferiority not shown (not
  proven worse)". Tasks in only one file are counted and reported, not dropped silently.
- `claim-b`: a missing file, a row missing a field (`state`, `branch`, `task_id`, `slice`,
  `success`), bad `--serving` JSON, or input with no complete fork (T1, T2 and S) stops with a
  message instead of a Python error or an empty card. The card lists untested slices (fewer than
  30 states), says how slices are named (positions pooled unless `--by-position`), and explains
  never route against not certified.
- `--margin` and `--session-margin` must be fractions in (0, 1): `10` is rejected instead of
  read as 1000%. `--help` for `claim-b` and `compare` shows defaults.
- `certify`: the card legend explains "decision only (wording unchecked)" and "held: reference
  noise"; the README documents `--certify-text-slices`, `--prompt-mode` and the harmony format.
- `import graduate.train` raises an error that names the new path, `graduate.prompting`.
- `--help` no longer refers to a paper that is not yet public.

## [0.2.0] - 2026-10-23

Certification by effect and session-level comparison: the methods the paper uses.

**Corrected before release (2026-10-23).** The bound first written for `claim-b` and `compare`,
the stricter of a task-clustered bootstrap and an "exact" bound conditional on the discordant
states, was not valid: the conditional bound treats the discordance rate as known, returns the
point estimate when the candidate is never better, and returns 0 when no task differs. At a
one-sided null it falsely certified 14–20% of slices at 30–60 states. It is replaced:

- `graduate certify`: text-reply slices read "decision only (wording unchecked)" and stay out of
  the certified share (their agreement is on the decision, not the wording);
  `--certify-text-slices` counts them. Slices where the reference disagrees with itself at or
  above alpha (`--reference-base-url`) stay on the card as "held: reference noise" instead of
  disappearing.
- `claim-b`: `cap_max_informative` comes from certified slices only (an uncertified slice is not
  routed); with no certified slice it is "not defined".
- `claim-b` and `compare` certify with a **finite-sample, task-level betting bound** on the
  per-task mean difference (magnitudes, not signs; `graduate.certify.stats.taskbounds`). In a
  120-cell simulation at one-sided nulls, with within-task correlation from 0 to 1, its worst
  false-certification rate is 1.1% at a nominal 5%.
- A task-cluster t bound and the bootstrap are printed for information. On forks the t bound
  falsely certifies up to 46%, so fork cards never use it. `compare` labels a result
  "supported (asymptotic only)" only with at least 100 tasks or two trials per task.
- `claim-b` controls multiplicity with **e-BH** on the finite-sample e-values (valid under the
  dependence that shared tasks create); the family is fixed before the e-values are read, and
  ineligible slices enter with e = 1.
- `compare` reads "cannot be decided" first when there are fewer than 3 / margin tasks.
- `certify` says "reference tool contract: not checked" when the traces carry no tool list,
  instead of treating the reference as admissible without comment.
- New extra: `pip install "graduate[completions]"` (transformers), which the completions path
  asks for.
- README: routing is described as a cascade (the candidate answers every turn; its answer is
  kept on certified slices), and `claim-b` is described as scoring forks, which need an
  environment runner Graduate does not ship.

The items below were written before the correction; where they mention "the stricter of a
task-clustered bootstrap and an exact bound" or "the binding one", read the bounds above.

- `graduate claim-b`: certify slices by outcome from forked conversations (the candidate answers
  one turn, the reference finishes). Signed net harm with the stricter of a task-clustered
  bootstrap and an exact bound, multiplicity control across slices, the reference's noise floor,
  "never route" and "vacuous" verdicts, and the smallest harm the evidence could detect. Every card
  states its composition (union bound over the routed turns per session) and its requirement (an
  environment that can be reset to a logged state).
- `graduate compare`: paired session-level regret of a candidate or hybrid against the reference
  on the same tasks, with its bound and the smallest detectable regret; reads JSONL or τ²-bench
  results.
- `graduate certify`: a `detect` column, the smallest disagreement rate the slice's conversations
  can rule out. A slice whose disagreement is significantly above alpha (its one-sided lower
  bound reaches alpha) is "not certified" and says more conversations will not help; every other
  slice not yet certified "cannot be decided with this evidence", with the planner's range when
  its observed rate is below alpha. card.md has one per-slice table; the second stays in
  card.json. Format-only causes that `--normalise-args` forgave are marked as such, the card says
  whether the normaliser was applied (its rule is in the legend), and tool names print plainly.
- `claim-b` cards report `cap_max_informative`: the largest router cap for which the per-turn
  bound still supports the session margin under the union bound.
- `graduate certify --prompt-mode completions`: the candidate's prompt is rendered from its own
  chat template (thinking off), fitted to `--prompt-tokens`, sent to `/completions`, and parsed
  with `graduate.prompting`. This is the path the paper's exams use. `chat` (the server's
  template and tool parser) stays the default.
- `graduate compare`: session-level non-vacuity. If the reference succeeds on less than twice
  the margin, the verdict reads "vacuous". Both bounds are printed, and the binding one is
  named.
- The reference contract line: a reference that calls tools outside its own tool list in more
  than 20% of sessions on a domain is not an admissible reference there, and nothing is
  certified against it.
- `claim-b`: slices with fewer than 30 states stay out of the multiple-comparison family.
  Zero-discordance slices get the exact zero-event bound. `states_needed` is sized at 80% power.
- **Import path renamed:** `graduate.train` is now `graduate.prompting` (`to_chat`,
  `tools_spec`, `parse_completion`, the Gemma parser). Code that imported
  `graduate.train.decode` or `graduate.train.data` from v0.1 must change its imports. No trainer
  was ever included; the old name only held prompting and parsing.

## [0.1.3] - 2026-10-22

- README: share `card.md` (example values redacted) when reporting, not `card.json`, which keeps
  raw values from your traces.
- Website: two source comments no longer name internal files.

## [0.1.2] - 2026-10-22

Two report-card fixes from a second new-user walkthrough.

- **Why a slice disagrees.** Each disagreeing call gets one cause, first match in this order:
  replied instead of acting, acted instead of replying, wrong tool (including a different number of
  calls), missing or extra argument, format-only argument, wrong argument value. `card.json` has
  the shares per slice and the first disagreeing call; `card.md` has a "Why slices disagree" table
  with example values redacted (digits as 0, emails as x@x.x), so "#W0000" vs "W0000" stays
  visible. Format-only means equal after the argument normaliser (version 1, printed on the card).
  Such differences are reported, not forgiven; `--normalise-args` counts them as agreement, and
  the card says so.
- **How many more conversations.** The estimate now uses the card's own test: simulated futures
  that append whole conversations resampled from yours, run through the same betting test. It is
  a range: at least N at the uncorrected level, up to N at the level corrected for the number of
  slices, each where 80% of simulated futures pass. Near the margin the card adds "estimates near
  the margin are unreliable; this is a range, not a promise". The old estimate ignored the
  correction and the cost of the always-valid test, and said "~1 more" when about 11 were needed.
  Reruns into the same `--out` never move the target closer unless the rate improved
  (`planner.json`). Certified slices record where they certified and the previous prediction.

## [0.1.1] - 2026-10-22

Fixes from a new-user walkthrough.

- The answer cache in `--out` is tied to the candidate (`--model`, `--base-url`, traces): reusing
  a folder for another candidate is refused instead of silently scoring the old answers. `--fresh`
  asks again.
- Failed requests are no longer cached; a rerun retries them. Failures are printed with the first
  error, counted in `card.md`, and the run exits with an error when every request fails.
- No API key is sent unless `--api-key-env` is given (it used to default to `OPENAI_API_KEY`);
  the reference endpoint has its own `--reference-api-key-env`.
- Plain error messages for a missing file, invalid JSON (with the line number), a file that does
  not match `--preset`, and `--alpha`/`--delta` outside (0, 1). `--help` shows defaults;
  `graduate --version`.
- The report card has a legend, shows the binding gate only on slices that did not pass, and says
  roughly how many more conversations a slice needs when evidence is short.
- `examples/mock_candidate.py` and CPU recipes (Ollama, llama.cpp) to try Graduate without a GPU;
  README sections on trace formats, terms and API keys; website corrected to what v0.1 does.

## [0.1.0] - 2026-10-21

First public release.

- `graduate certify` CLI: ask a candidate model every logged state of your traces and get a report
  card of the traffic slices it is certified to handle.
- Certifier statistics: exact binomial bounds, multiplicity control (Bonferroni, Holm,
  Benjamini–Hochberg/Yekutieli), anytime-valid betting test, power planning.
- Trace ingest with presets for OpenAI chat, Hermes, Toucan, Nemotron, SWE-rebench and τ²-bench.
- Session-level time-ordered splits, deduplication and slicing.

[0.2.0]: https://github.com/nstream-ai/graduate/releases/tag/v0.2.0
[0.1.3]: https://github.com/nstream-ai/graduate/releases/tag/v0.1.3
[0.1.2]: https://github.com/nstream-ai/graduate/releases/tag/v0.1.2
[0.1.1]: https://github.com/nstream-ai/graduate/releases/tag/v0.1.1
[0.1.0]: https://github.com/nstream-ai/graduate/releases/tag/v0.1.0
