import argparse
import json

from src.agents.llm_client import DEFAULT_JUDGE_MODEL, DEFAULT_MODEL, build_clients
from src.agents.task_spec_cache import DEFAULT_TASK_SPEC_CACHE, TaskSpecCache, add_cache_arguments
from src.benchmark import DEFAULT_BENCHMARK_PATH, load_benchmark, run_benchmark
from src.benchmark.runner import select_benchmark_tasks
from src.experiments import add_experiment_arguments, validate_experiment, add_reasoning_arguments
from src.history import DEFAULT_HISTORY_PATH, ExperimentStore
from src.evolution.prompt_registry import PromptRegistry
from src.experiments import preflight_execution


def print_task(result) -> None:
    print(
        f"{result.task_id}: first={result.first_attempt_score:.2f}, "
        f"visible={result.final_visible_score:.2f}, "
        f"hidden={result.hidden_score:.2f}, attempts={result.attempt_count}"
        f"/{result.attempt_budget}, budget={result.attempt_budget_source}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a fixed SkillForge prompt on the shared problem catalog."
    )
    parser.add_argument(
        "benchmark",
        nargs="?",
        default=str(DEFAULT_BENCHMARK_PATH),
        help=f"Problem catalog JSON file (default: {DEFAULT_BENCHMARK_PATH}).",
    )
    parser.add_argument(
        "--split",
        action="append",
        choices=("train", "validation", "hidden"),
        help="Run only this split; repeat to select multiple splits.",
    )
    parser.add_argument(
        "--category",
        action="append",
        help="Run only this category; repeat to select multiple categories.",
    )
    parser.add_argument("--prompt-id", help="Registered prompt version to evaluate.")
    parser.add_argument("--prompt-registry", help="Separate prompt registry for this language/execution workspace.")
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=None,
        help=(
            "Override each task-analysis LLM attempt decision. "
            "Explicit --config defaults to three (single_shot: one); otherwise "
            "each task gets its own LLM-selected budget."
        ),
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Ollama model that generates and repairs code (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument("--llm-judge", action="store_true")
    parser.add_argument(
        "--judge-model",
        default=None,
        help=(
            "Ollama model for advisory review; same-model opinions are correlated. "
            f"Implies --llm-judge (default when judging: {DEFAULT_JUDGE_MODEL})."
        ),
    )
    parser.add_argument("--history-db", default=str(DEFAULT_HISTORY_PATH))
    parser.add_argument("--no-history", action="store_true")
    parser.add_argument("--run-id", help="Persistent ID for this benchmark sweep (default: generated UUID).")
    parser.add_argument("--resume", action="store_true", help="Resume --run-id with the same experiment settings.")
    add_cache_arguments(parser, default=DEFAULT_TASK_SPEC_CACHE)
    add_experiment_arguments(parser)
    add_reasoning_arguments(parser)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    history_store = None
    try:
        mode, language = validate_experiment(args.config, args.seed, args.language)
        if args.resume and not args.run_id:
            raise ValueError("--resume requires --run-id")
        if args.no_history and (args.resume or args.run_id is not None):
            raise ValueError("--run-id/--resume require history storage")
        dataset = load_benchmark(args.benchmark)
        tasks = select_benchmark_tasks(dataset, args.split, args.category, args.language)
        for task in tasks:
            preflight_execution(task.language, task.execution_mode)
        registry_options = {"prompt_registry": PromptRegistry(args.prompt_registry)} if args.prompt_registry else {}
        client, judge_client = build_clients(
            model=args.model,
            judge_model=args.judge_model,
            llm_judge=args.llm_judge,
            context_window=args.context_window,
        )
        if not args.no_history:
            history_store = ExperimentStore(args.history_db)
        print("Generator model:", "auto (qwen2.5-coder:7b or :14b, chosen per task)"
              if getattr(client, "router", None) is not None else client.model)
        print("Judge model:", judge_client.model if judge_client else "disabled")
        print("Configuration:", mode)
        print("Reasoning mode:", args.reasoning_mode)
        print("Language:", args.language or "from catalog")
        print("Seed:", args.seed if args.seed is not None else "unseeded")
        summary = run_benchmark(
            client,
            dataset,
            splits=args.split,
            categories=args.category,
            prompt_id=args.prompt_id,
            **registry_options,
            max_attempts=args.max_attempts,
            judge_client=judge_client,
            history_store=history_store,
            on_task_complete=print_task,
            config_name=args.config,
            reasoning_mode=args.reasoning_mode,
            seed=args.seed,
            language=args.language,
            run_id=args.run_id,
            resume=args.resume,
            task_spec_cache=(
                None if args.no_task_spec_cache else TaskSpecCache(args.task_spec_cache_dir)
            ),
            on_sweep_start=lambda run_id: print("Benchmark run ID:", run_id, flush=True),
        )
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"\nERROR: {exc}\n")
    finally:
        if history_store is not None:
            history_store.close()

    print("\nBENCHMARK SUMMARY")
    print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
