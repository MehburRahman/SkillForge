"""Shared experiment options and reproducible request seeds."""

import hashlib
import json

from src.benchmark.execution_mode import ExecutionMode, validate_execution
from src.benchmark.language import Language


CONFIG_NAMES = ("single_shot", "best_of_n", "scalar_repair", "full", "retrieval")
REASONING_MODES = ("direct", "plan_critique")
LANGUAGES = tuple(language.value for language in Language)
DEFAULT_EXPERIMENT_ATTEMPTS = 3
SEED_POLICY = "sha256-v1"


def validate_reasoning_mode(mode):
    if mode not in REASONING_MODES:
        raise ValueError(f"reasoning_mode must be one of: {', '.join(REASONING_MODES)}")
    return mode


def add_reasoning_arguments(parser):
    parser.add_argument('--reasoning-mode', choices=REASONING_MODES, default='direct',
                        help='Plan and review the algorithm before coding; adds counted model calls.')


def validate_seed(seed):
    # The base seed is persisted as a SQLite signed 64-bit integer.
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
    ):
        raise ValueError("seed must be a non-negative integer")
    if seed is not None and seed > 2**63 - 1:
        raise ValueError("seed must fit in a signed 64-bit integer")


def validate_experiment(config_name=None, seed=None, language=None):
    """Reject unsupported work before any model calls or history writes."""
    if config_name is not None and config_name not in CONFIG_NAMES:
        raise ValueError(f"config_name must be one of: {', '.join(CONFIG_NAMES)}")
    validate_seed(seed)
    language = "python" if language is None else language
    if language not in LANGUAGES:
        raise ValueError(f"language must be one of: {', '.join(LANGUAGES)}")
    if config_name == "retrieval":
        raise ValueError("retrieval is not implemented yet (project plan task 3.2)")
    return config_name or "full", language


def validate_generation_execution(language="python", execution_mode="stdio", entry_point=None):
    """Validate the language/mode interface for generation and repair."""
    return validate_execution(language, execution_mode, entry_point)


def request_seed(base_seed, task_key, stage, call_index):
    """Stable across processes, task ordering, configurations and prompt versions."""
    payload = json.dumps(
        [SEED_POLICY, base_seed, task_key, stage, call_index],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def add_experiment_arguments(parser):
    parser.add_argument('--context-window', type=int, default=8192,
                        help='Explicit Ollama context window in tokens (1024–32768).')
    parser.add_argument(
        "--config", choices=CONFIG_NAMES,
        help=("Experiment arm: fixed three-candidate budget unless --max-attempts "
              "overrides it; single_shot always uses one. Omit for the existing "
              "full loop with a dynamic budget."),
    )
    parser.add_argument(
        "--seed", type=int,
        help="Base seed for reproducible model requests (omitted: unseeded).",
    )
    parser.add_argument(
        "--language", choices=LANGUAGES, default=None,
        help="Task language, or benchmark language filter (default: catalog value; ad hoc: python).",
    )


def add_execution_arguments(parser):
    parser.add_argument("--execution-mode", choices=[mode.value for mode in ExecutionMode],
                        help="Ad hoc execution contract (default: stdio); catalog tasks declare their own.")
    parser.add_argument("--entry-point", help="Function name for function-mode tasks.")


def preflight_execution(language, execution_mode="stdio"):
    """Check compiled toolchains before any model call; interpreted languages need none."""
    if language == "scala":
        from src.verifier.runners.scala import preflight
        return preflight(execution_mode)
    if language == "cpp":
        from src.verifier.runners.cpp import preflight
        return preflight(execution_mode)
    if language == "java":
        from src.verifier.runners.java import preflight
        return preflight(execution_mode)
    return None
