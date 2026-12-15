# SkillForge

**An offline AI coding assistant that writes code, tests it, and fixes it, using only local language models.**

You describe a programming problem. SkillForge generates a solution with a local LLM (Qwen2.5-Coder 7B/14B via Ollama), runs it against tests, reads the failures, and repairs the code until it passes or the attempt budget runs out. Every verdict is backed by executed tests, not by the model's own opinion. Nothing leaves your machine.

*Tech: Python · FastAPI · React + TypeScript · Ollama · SQLite · Docker*

![Solve page](skillforge/docs/screenshots/solve-form.png)

## What it does

- **Solves problems in 5 languages:** Python, JavaScript, Java, C++ and Scala. Each language works in three modes: stdin/stdout programs, functions, and HTTP services. Generated servers are started and tested with real HTTP requests.
- **Writes its own tests when you have none.** The model proposes test inputs, a separately written reference program computes the expected outputs, and a reviewer model checks them. When two references disagree, the tests are not trusted.
- **Repairs failing code.** Compiler errors, wrong answers, crashes and timeouts are turned into structured feedback for the next attempt. The best attempt is kept.
- **Picks the model automatically.** `auto` starts with the fast 7B model and switches to 14B only when a test actually fails.
- **Improves its own prompts.** A prompt-evolution loop proposes new system prompts and adopts one only if it wins a paired statistical test (exact McNemar) on held-out tasks, with automatic rollback if results drop later.
- **Converts Word/PDF documents to LaTeX.** Plain text is converted by exact rules. The model handles tables, equations and figures. The output is compiled and checked against the source for missing or invented content.
- **Web interface:** live progress for every step, a Stop button for long jobs, full run history, and voice input transcribed locally with Whisper.

## Results

Hidden-test benchmark of 60 MBPP tasks (tests the model never sees while solving):

| Model | Passed | Avg. time per task |
|---|---|---|
| Qwen2.5-Coder 7B | 42 / 60 (70.0%) | 70 s |
| Qwen2.5-Coder 14B | 46 / 60 (76.7%) | 321 s |
| **Auto (7B → 14B on failure)** | **46 / 60 (76.7%)** | **135 s** |

Auto routing matches the 14B model's accuracy at about **2.4× less time** per task. A fast path for easy tasks cut solving time by 41% on a 12-task sample with identical hidden-test results.

The project has 1,400+ automated backend tests and 45 frontend tests.

## How it works

```
problem ─► analyse ─► generate code ─► compile & run tests ─► grade
             │              ▲                                   │
             │              └──────── repair with feedback ◄────┘ (fail)
             └─► generate tests (reference program + reviewer) if none given
```

1. **Analyse:** extract the input/output format, constraints and difficulty. Results are cached.
2. **Test:** use supplied tests, or generate and verify new ones.
3. **Generate and execute:** compile and run the candidate in a separate process. Scala HTTP services run in Docker.
4. **Grade:** PASS only when every test passes. Results the system can't confirm are marked REVIEW or UNVERIFIED, never PASS.
5. **Repair:** feed categorised failures back to the model, within a bounded attempt budget.

Every run, attempt and model call is stored in SQLite for analysis and for prompt evolution.

## Screenshots

| Verdict and evidence | Generated solution |
|---|---|
| ![Solve result](skillforge/docs/screenshots/solve-result.png) | ![Generated code](skillforge/docs/screenshots/solve-code.png) |

| Run history | Word → LaTeX conversion |
|---|---|
| ![Runs page](skillforge/docs/screenshots/runs.png) | ![Convert page](skillforge/docs/screenshots/convert.png) |

## Run it

Requirements: Python 3.11+, Node.js 18+, [Ollama](https://ollama.com). The JDK 21, a C++ compiler and Scala CLI are needed only for those languages, and Docker only for Scala HTTP problems.

```bash
ollama pull qwen2.5-coder:7b          # optional: qwen2.5-coder:14b
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cd skillforge/frontend && npm install && cd ..
```

Start each part in its own terminal, from `skillforge/`:

```bash
ollama serve                          # local models
python run_api.py                     # API at http://127.0.0.1:8000
cd frontend && npm run dev            # UI at http://127.0.0.1:5173
```

Run the tests:

```bash
python -m pytest -q
cd frontend && npm test
```

## Project structure

```
skillforge/
├── api/            FastAPI server, job queue, cancellation, speech transcription
├── frontend/       React + TypeScript UI (Vite)
├── src/
│   ├── agents/     task analysis, code/test generation, model routing, repair
│   ├── verifier/   sandboxed execution for 5 languages and HTTP services
│   ├── evaluation/ grading and statistics
│   ├── evolution/  prompt evolution with paired testing and rollback
│   ├── latex/      Word/PDF → LaTeX conversion and checks
│   └── history/    SQLite experiment store
├── benchmark/      MBPP-based task catalogs (train / validation / hidden)
└── tests/          backend test suite
```

## More documentation

- [Detailed usage](skillforge/docs/USAGE.md): CLI runners, benchmarks, language toolchains, converter options
- [Pipeline diagram](skillforge/docs/pipeline.md)
- [Step-by-step project guide](skillforge/docs/project-guide/README.md)
