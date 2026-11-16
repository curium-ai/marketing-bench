import os
from pathlib import Path

import yaml
from dotenv import dotenv_values

from .models import Budget

DEFAULT_MODEL = "gpt-6-sol"
# The grader the published results used. Changing it changes every score.
DEFAULT_JUDGE_MODEL = "gpt-6-sol"
BENCHMARK_CONFIG = Path(__file__).with_name("benchmark.yaml")


def _env(env_path: Path | None = None) -> dict:
    # No interpolation: a literal key containing $ is not expanded into other secrets.
    values = dotenv_values(env_path or Path.cwd() / ".env", interpolate=False)
    return {**{k: v for k, v in values.items() if v is not None}, **os.environ}


def get_api_key(env_path: Path | None = None) -> str:
    env = _env(env_path)
    key = env.get("OPENAI_API_KEY") or env.get("openai_api_key")
    if not key or not key.strip() or key.strip().startswith("your-"):
        raise ValueError("Set OPENAI_API_KEY in the environment or in .env in this folder.")
    return key.strip()


def get_provider_key(name: str, env_path: Path | None = None) -> str:
    """A non-OpenAI provider's key, e.g. ANTHROPIC_API_KEY."""
    key = _env(env_path).get(name)
    if not key or not key.strip():
        raise ValueError(f"Set {name} in the environment or in .env in this folder.")
    return key.strip()


def get_setting(name: str) -> str | None:
    return _env().get(name) or None


def get_model(judge: bool = False) -> str:
    env = _env()
    if judge:
        return env.get("MARKETING_BENCH_JUDGE_MODEL") or DEFAULT_JUDGE_MODEL
    return env.get("MARKETING_BENCH_MODEL") or DEFAULT_MODEL


def load_budget(path: Path = BENCHMARK_CONFIG) -> Budget:
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict) or not isinstance(config.get("budget"), dict):
        raise ValueError(f"{path} must contain a budget mapping")
    return Budget(**config["budget"])
