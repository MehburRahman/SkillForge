# SkillForge pipeline

This diagram describes the current implementation, including compiler-focused
repair, blind review of generated tests, duplicate tracking, model-call recording,
and prompt evolution. Solid
arrows show processing; dashed arrows show stored data and shared instructions.

```mermaid
flowchart TD
  subgraph Entry[Inputs and orchestration]
    U[User] --> UI[React browser: Solve, Runs, Evolution]
    UI --> API[FastAPI: validate request and execution contract]
    API --> Q[Persistent job queue and model worker]
    CLI[Command-line solve or benchmark] --> PRE
    Q --> PRE[Resolve catalog or ad hoc task; preflight runtime]
    PRE --> SPEC[Analyze task or reuse validated TaskSpec cache]
    SPEC --> TESTS[Load visible tests; generate tests for ad hoc stdio if absent]
  end

  subgraph Solve[Candidate generation and repair]
    TESTS -->|Supplied visible suite| GEN[Coding model via Ollama: requirements plus versioned strategy]
    TESTS -->|Generated suite| TR[Blind model review: validate input and derive answers]
    TR -->|Agreement and valid cases| GEN
    TR -->|Cannot derive answers| ORACLE[Generate a separate reference from the original question]
    ORACLE --> ORUN[Validate inputs and derive outputs by execution]
    ORUN -->|Valid inputs and matching outputs| GEN
    ORUN -->|Invalid inputs or disagreement| TESTS
    ORUN -->|Reference fails; bounded repair remains| ORACLE
    ORUN -->|Reference budget exhausted| TESTS
    TR -->|Rejected; generation retries remain| TESTS
    TR -->|Retry limit| TESTSTOP[Stop before candidate generation]
    GEN --> CODE[Complete candidate source]
    CODE --> EXEC[Execute visible tests; reuse exact repeated compilation failures]
    EXEC --> FG[Functional grader: expected results]
    EXEC --> RG[Runtime grader: compilation, crashes, deadlines]
    CODE --> CG[Constraint grader: supported static checks]
    FG --> J[Optional semantic judge; skipped after compilation failure]
    RG --> J
    CG --> J
    FG --> VER[Aggregate verdict: PASS, FAIL, REVIEW]
    RG --> VER
    CG --> VER
    J --> VER
    VER --> STRAT{Continue under selected strategy?}
    STRAT -->|Full or adaptive repair| FB[Bounded feedback; focused compiler evidence when needed]
    STRAT -->|Scalar repair| SC[Aggregate pass count]
    FB --> REPAIR[Repair model: prior code plus versioned strategy]
    SC --> REPAIR
    REPAIR -->|Full source| CODE
    REPAIR -->|Repeated or consecutive compiler failures| EDIT[Propose exact source edits in JSON]
    EDIT --> EDITOK{Unique non-overlapping anchors and changed source?}
    EDITOK -->|Yes| CODE
    EDITOK -->|No| REPEAT[Record rejection; retain previous source and repair limits]
    REPEAT --> CODE
    STRAT -->|Independent sampling| GEN
    STRAT -->|Pass, budget, repeat stop, or non-actionable review| BEST[Select best evaluated candidate]
    BEST --> RESULT[Return code, verdict, evidence, costs, and stop reason]
  end

  subgraph Bench[Benchmark assessment]
    BEST -->|Benchmark task| FREEZE[Freeze selected code and visible checkpoint]
    FREEZE --> HIDDEN[Evaluate the task's hidden suite; suppress case diagnostics]
    HIDDEN --> REPORT[Visible and hidden scores; benchmark report]
  end

  subgraph Evolve[Cross-task prompt evolution]
    START[Explicit Evolution UI, API, or CLI action] --> READY
    TRAIN[Unused completed train runs; visible attempt signals] --> READY{Matching workspace and sufficient evidence?}
    READY -->|No| BLOCK[Show readiness and blocking reason]
    READY -->|Yes| RESERVE[Reserve a frozen training snapshot]
    RESERVE --> META[Meta-prompt model: generalized training failure patterns]
    META --> VALID[Validate proposal JSON, contracts, and duplicates]
    VALID -->|Rejected format; bounded retry exhausted| ERROR[Persist rejected response and exact error]
    ERROR -->|Explicit one-time recovery with same snapshot| META
    VALID -->|Valid new proposal| CAND[Register inactive candidate prompt]
    CAND --> PAIR[Run baseline and candidate on validation tasks using the shared solve and benchmark pipeline]
    PAIR --> COMP{Paired improvement meets promotion criteria?}
    COMP -->|Yes| PROMOTE[Activate candidate; archive parent]
    COMP -->|No| REJECT[Reject candidate; retain active parent]
    PROMOTE --> MONITOR[Monitor comparable future training outcomes]
    MONITOR -->|Regression exceeds threshold| ROLLBACK[Restore parent for future runs]
    MONITOR -->|No qualifying regression| KEEP[Keep candidate active]
  end

  subgraph Storage[Persistence and visibility]
    PR[(prompts.json: versions and active strategy)]
    DB[(experiments.sqlite3: attempts, evidence, model requests, benchmarks, evolution)]
    JOBDB[(api_jobs.sqlite3: jobs and replayable events)]
  end

  PR -.-> GEN
  PR -.-> REPAIR
  PR -.-> META
  PROMOTE --> PR
  REJECT --> PR
  ROLLBACK --> PR
  VER -.-> DB
  RESULT -.-> DB
  REPORT -.-> DB
  META -.->|Request, response, usage| DB
  GEN -.->|Request, response, usage| DB
  REPAIR -.->|Request, response, usage| DB
  TR -.->|Request, blind derivation, usage| DB
  ORACLE -.->|Reference requests, code, usage| DB
  EDIT -.->|Request, edit response, usage| DB
  DB -.->|Training signals only| TRAIN
  DB -.-> UI
  Q -.-> JOBDB
  JOBDB -.->|Server-sent events and reconnect| UI
```

## Candidate execution

```mermaid
flowchart TD
  SOURCE[Candidate source plus visible suite] --> LANG{Language}
  LANG -->|Python| PY[Python subprocess]
  LANG -->|JavaScript| JS[Node.js subprocess]
  LANG -->|Scala| COMPILE[Scala CLI: offline compilation to JAR]
  COMPILE --> OK{Compilation successful?}
  OK -->|No| CE[Compiler evidence; focused repair; skip semantic judge]
  OK -->|Yes| JVM[JDK execution]
  PY --> MODE{Execution contract}
  JS --> MODE
  JVM --> MODE
  MODE -->|stdio| IO[Provide stdin and compare stdout]
  MODE -->|function| FN[Trusted native assertions call required entry point]
  MODE -->|Scala HTTP| HTTP[Docker runner by default; explicit local development option]
  HTTP --> SERVER[Fresh server per scenario; loopback port 0 and port-file readiness]
  SERVER --> REQUESTS[Send scenario requests in order; check status, UTF-8 body, and headers]
  REQUESTS --> CLEAN[Close connections and terminate server process group]
  IO --> EVIDENCE[Collect results, diagnostics, timings, and environment]
  FN --> EVIDENCE
  CLEAN --> EVIDENCE
  CE --> EVIDENCE
  EVIDENCE --> GRADERS[Shared deterministic graders]
```

Scala is pinned to Scala CLI 1.18.0, Scala 3.3.8, and JDK 21.0.13.
Compilation has a separate 180-second deadline. Candidate JVMs use a 256 MiB
heap. HTTP startup and complete requests have deadlines. Function and HTTP
ad hoc tasks require supplied trusted assertions or scenarios.

## Strategy and stopping policy

| Strategy | Next candidate | Stop behavior |
| --- | --- | --- |
| Adaptive default | Repair from full visible feedback | Pass, chosen attempt budget, bounded repeat stop, or non-actionable review |
| `full` | Repair from full visible feedback | Pass, fixed candidate budget, or non-actionable review |
| `scalar_repair` | Repair using the aggregate pass count | Pass, fixed candidate budget, or non-actionable review |
| `best_of_n` | Independent generation | Consume the full sample budget and select the best |
| `single_shot` | No next candidate | Evaluate one candidate |

All evaluated attempts are ranked; the returned source belongs to the best
attempt. Fixed-budget strategies count repeated generated candidates. Only exact
repeats of compiler failures reuse deterministic compilation evidence; executable
candidates run again. Model calls, seeds, options, finish reasons, and usage are
saved when history is enabled. The browser receives live stages and attempt events.

## Evolution eligibility and validation

Evolution launches explicitly. It uses unused completed `train` runs for the
active prompt in one language/execution workspace. Ad hoc, validation, and final
hidden task splits do not supply training observations. Each failure category is
counted once per affected run.

The trigger requires at least 20 new completed training runs and at least three
failure categories present in three runs each. It also checks for an active prompt,
an in-progress proposal, and cooldown requirements. Reservation consumes the
training snapshot even if proposal work fails.

The meta-agent receives generalized visible failure observations, not raw hidden
test cases or task answers. Schema and semantic checks require a changed general
prompt that preserves the language and execution contract. Duplicate rejected
prompts are blocked. Newly classified proposal-validation failures permit one
explicit recovery attempt using the original snapshot and unchanged settings.

Paired validation runs the baseline and candidate on the same validation task IDs,
toolchain, seeds, model options, and attempt budgets. Both arms use the full repair
strategy. The candidate arm reuses the baseline's task analyses. Each task uses its
visible suite for repair, freezes its best source, and then runs its hidden suite.
Binary outcomes require visible and hidden success plus the deterministic gates.

Promotion requires more candidate-only passes than baseline-only passes and an
exact one-sided McNemar p-value below 0.10. Rejection preserves the active parent.
After promotion, rollback monitoring compares the first 20 matching future
training runs with a frozen 20-run parent reference, when a comparable reference
exists. A pass-rate drop strictly greater than five percentage points restores the
parent for future runs. Existing benchmark sweeps retain their pinned prompt.

Hidden case inputs, outputs, and diagnostics do not enter repair or prompt
evolution. The benchmark may invoke an optional advisory judge after hidden
execution using redacted evidence and aggregate grades. Ordinary solve runs use
only visible tests.

## Main implementation files

| Responsibility | File |
| --- | --- |
| Browser workspace | `frontend/src/App.tsx`, `Solve.tsx`, `Runs.tsx`, `Evolution.tsx` |
| API request resolution | `api/main.py`, `api/models.py`, `api/service.py` |
| Job queue and event replay | `api/jobs.py` |
| Task analysis and caching | `src/agents/task_spec.py`, `task_spec_cache.py` |
| Initial generation and repair | `src/agents/code_generator.py`, `refinement_agent.py` |
| Model calls, usage, seeds, recording | `src/agents/llm_client.py` |
| Candidate loop | `src/reinforcement_loop.py` |
| Execution and output verification | `src/verifier/outcome_verifier.py`, `src/verifier/runners/` |
| Grading and verdict | `src/evaluation/pipeline.py`, `aggregator.py` |
| Feedback and bounded diagnostics | `src/feedback/collector.py`, `evidence.py` |
| Benchmark and frozen hidden assessment | `src/benchmark/runner.py` |
| Evolution workflow | `src/evolution/workflow.py`, `trigger.py`, `prompt_evolver.py` |
| Proposal model | `src/agents/metaprompt_agent.py` |
| Paired comparison and promotion | `src/evolution/validator.py`, `promotion.py`, `src/evaluation/statistics.py` |
| Experiment persistence | `src/history/experiment_store.py` |
| Prompt versions | `src/evolution/prompt_registry.py` |

The two improvement mechanisms are code repair within a task and validated prompt
changes across tasks. Model weights remain fixed throughout these workflows.
