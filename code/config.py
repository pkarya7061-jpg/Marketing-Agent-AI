"""Configuration and environment loading for the campaign analysis agent."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR if (CODE_DIR / "dataset").is_dir() else CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
CAMPAIGN_BRIEFS_DIR = DATASET_DIR / "campaign_briefs"
MEDIA_DIR = DATASET_DIR / "media"

DEFAULT_INPUT_CSV = DATASET_DIR / "marketing_requests.csv"
DEFAULT_OUTPUT_CSV = REPO_ROOT / "output.csv"
TRACES_DIR = CODE_DIR / "traces"
DEFAULT_TRACES_PATH = TRACES_DIR / "scored_traces.jsonl"
DEFAULT_USAGE_JSON_PATH = TRACES_DIR / "usage_stats.json"
CACHE_DIR = CODE_DIR / ".cache"

EVAL_DIR = CODE_DIR / "evaluation"
DEFAULT_EVAL_MD_PATH = EVAL_DIR / "evaluation.md"
DEFAULT_USAGE_MD_PATH = EVAL_DIR / "usage_report.md"

DEFAULT_MODEL = "gemini-3.5-flash-lite"

# Estimated USD cost per 1M tokens for Gemini Flash-Lite tier (overridable via env vars).
DEFAULT_INPUT_COST_PER_1M = 0.075
DEFAULT_OUTPUT_COST_PER_1M = 0.30


def _parse_env_file(path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    if not path.is_file():
        return values
    try:
        content = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return values
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            values[key] = val
    return values


def load_runtime_settings() -> Dict[str, str]:
    """Load non-hardcoded runtime configuration from env vars and local env files."""
    candidate_files = [
        REPO_ROOT / ".env",
        REPO_ROOT / ".env.local",
        REPO_ROOT / "Key.env",
        REPO_ROOT / "key.env",
        CODE_DIR / ".env",
        CODE_DIR / "Key.env",
        REPO_ROOT.parent / ".env.local",
        REPO_ROOT.parent / ".env",
        REPO_ROOT.parent / "Key.env",
    ]
    merged: Dict[str, str] = {}
    for env_path in reversed(candidate_files):
        merged.update(_parse_env_file(env_path))

    # Process environment takes precedence over files.
    for key in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_MODEL",
        "GEMINI_RPM",
        "GEMINI_INPUT_COST_PER_1M",
        "GEMINI_OUTPUT_COST_PER_1M",
    ):
        if os.environ.get(key):
            merged[key] = os.environ[key]

    api_key = merged.get("GEMINI_API_KEY") or merged.get("GOOGLE_API_KEY") or ""
    model = merged.get("GEMINI_MODEL") or DEFAULT_MODEL
    return {
        "api_key": api_key,
        "model": model,
        "rpm": merged.get("GEMINI_RPM", "13"),
        "input_cost_per_1m": merged.get("GEMINI_INPUT_COST_PER_1M", str(DEFAULT_INPUT_COST_PER_1M)),
        "output_cost_per_1m": merged.get("GEMINI_OUTPUT_COST_PER_1M", str(DEFAULT_OUTPUT_COST_PER_1M)),
    }
