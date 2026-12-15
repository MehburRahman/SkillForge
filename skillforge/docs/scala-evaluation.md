# Scala evaluation: steps 1–3

The Scala program/function browser evaluation, failure review and workflow fixes, and Docker HTTP browser evaluation are complete. Thirty real task runs were archived across the baseline, feedback-only pilot, and final implementation. All jobs completed without infrastructure failures; solution correctness is scored separately.

The final implementation passed visible tests on **7/15 tasks** and all hidden tests on **4/15 tasks**. It repaired one task successfully within the same run. These results do not demonstrate improved model performance.

| Evaluation | Tasks | First passes | Final visible passes | All hidden tests pass | Repair successes | Model calls |
| --- | --- | --- | --- | --- | --- | --- |
| stdio-baseline | 6 | 4 | 5 | 4 | 1/2 | 19 |
| function-baseline | 3 | 1 | 1 | 1 | 0/2 | 13 |
| stdio-feedback-fixed | 6 | 4 | 5 | 3 | 1/2 | 19 |
| stdio-requirements-fixed | 6 | 3 | 4 | 3 | 1/3 | 21 |
| function-requirements-fixed | 3 | 1 | 1 | 1 | 0/2 | 13 |
| http-requirements-fixed | 6 | 2 | 2 | 0 | 0/4 | 25 |

For the nine matching program/function tasks, baseline visible passes were 6/9 and hidden passes were 5/9; the final implementation scored 5/9 and 4/9 respectively. The feedback-only program pilot retained 5/6 visible passes but fell from 4/6 to 3/6 hidden passes. Reduced diagnostic size did not establish better solutions.

Model: `qwen2.5-coder:7b`; digest: `dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364`; Ollama `0.32.5`. All runs used seed 42, explicit context 4096, the `full` strategy, and at most three candidates. Scala CLI 1.18.0 / Scala 3.3.8 / JDK 21.0.13 were preflighted, with exact toolchain metadata saved per workspace. HTTP used the prepared image `sha256:70033465c9d8f7df9481f4b3f25e8e1b9f87287345a17ca826aa0f707a5fbb64`.

The original-specification clarification changes initial generation as well as repair. Only 2/9 paired first candidates were identical. Treat this as a small comparison of implementation revisions, not an isolated repair ablation or statistically validated promotion. Local timings include background load; no latency improvement is claimed.

## What changed

- Real catalog browser sweeps use dedicated workspaces and preserve saved history, screenshots, visible model requests, token usage, and immutable manifests. Advanced browser settings now expose fixed-budget experiment strategies.
- Runtime/compiler evidence precedes functional examples in the shared evidence allowance. Identical diagnostics are removed, long outputs are bounded, and compiler source locations remain visible.
- Full Scala program repair adds an input-parsing diagnosis only when visible evidence shows a numeric line passed to StdIn.readInt/readLong. Pass-count-only repair never reads detailed evidence.
- The original problem and execution contract are explicitly authoritative over fallible analyzer summaries/examples. The coin task revealed an analyzer input format that omitted target.
- Explicit model context participates in task-analysis cache and benchmark resume identities. Generation/repair fingerprints also cover feedback policy sources.
- Resume reconnects to pending jobs and skips completed tasks. A real reconnect preserved its saved run ID with zero additional model calls.
- Exported task metadata contains only ID/title/split. Hidden evaluation uses frozen selected code, makes no model calls, and saves aggregate scores without hidden cases or diagnostics. The review tool rejects mixed provenance, changed toolchains, fixture-bearing metadata, and stale hidden caches.

## Final task results

| Task | Mode | First visible score | Selected visible score | Hidden score | Attempts | Observed visible failures |
| --- | --- | --- | --- | --- | --- | --- |
| scala_dag_paths_hidden | stdio | 1.00 | 1.00 | 0.50 | 1 | none |
| scala_maximum_rectangle_validation | stdio | 0.00 | 1.00 | 1.00 | 2 | compilation_error |
| scala_minimum_coins_train | stdio | 0.00 | 0.00 | 0.00 | 3 | input_parsing |
| scala_range_updates_hidden | stdio | 1.00 | 1.00 | 1.00 | 1 | none |
| scala_shortest_paths_train | stdio | 1.00 | 1.00 | 1.00 | 1 | none |
| scala_weighted_intervals_validation | stdio | 0.00 | 0.00 | 0.00 | 3 | compilation_error |
| scala_balanced_partition_hidden | function | 0.50 | 0.50 | 0.50 | 3 | compilation_error, incorrect_answer |
| scala_edit_distance_validation | function | 1.00 | 1.00 | 1.00 | 1 | none |
| scala_four_string_subsequence_train | function | 0.50 | 0.50 | 0.50 | 3 | compilation_error, incorrect_answer |
| scala_counter_train | http | 0.00 | 0.00 | 0.00 | 3 | compilation_error, runtime_exception |
| scala_http_edits_validation | http | 1.00 | 1.00 | 0.50 | 1 | none |
| scala_http_intervals_hidden | http | 0.00 | 0.00 | 0.00 | 3 | http_response |
| scala_queue_hidden | http | 0.00 | 0.00 | 0.00 | 3 | compilation_error |
| scala_statistics_validation | http | 1.00 | 1.00 | 0.00 | 1 | none |
| scala_store_train | http | 0.00 | 0.00 | 0.00 | 3 | compilation_error, timeout |

Coin input parsing remained unsolved. Four-string subsequences and balanced partitioning retained only partial visible success. HTTP statistics and edit-distance services passed visible scenarios; neither passed every hidden scenario. Store candidates had compiler/response/deadline failures, and counter candidates compiled after repair but registered duplicate contexts for one path and failed startup. Queue and scheduling candidates remained unsolved. Hidden diagnostics were excluded from repair and evolution.

## Validation and artifacts

The full backend suite passed 814 tests; its opt-in Docker test passed separately. After the archive metadata guard, 13 review checks passed. Fifteen frontend tests, the production frontend build, and six deterministic browser checks passed. Thirty real task runs plus a resume check completed. No candidate Docker containers or listeners on evaluation ports 18766/5174 remained.

Per-workspace reports, manifests, model logs, screenshots, and saved candidates are under the following ignored experiment directories:

- [stdio-baseline](../data/workspaces/scala-evaluation-stdio-baseline/report.md)
- [function-baseline](../data/workspaces/scala-evaluation-function-baseline/report.md)
- [stdio-feedback-fixed](../data/workspaces/scala-evaluation-stdio-feedback-fixed/report.md)
- [stdio-requirements-fixed](../data/workspaces/scala-evaluation-stdio-requirements-fixed/report.md)
- [function-requirements-fixed](../data/workspaces/scala-evaluation-function-requirements-fixed/report.md)
- [http-requirements-fixed](../data/workspaces/scala-evaluation-http-requirements-fixed/report.md)

[Combined JSON results](../data/workspaces/scala-evaluation-comparison.json) · [Reproduction instructions](USAGE.md#reproducible-real-model-catalog-evaluation)

The next evaluation should use additional independently verified, unseen problems and compare model/strategy choices under matching budgets. Same-task repair and cross-task evolution remain separate measurements; no prompt promotion was performed.
