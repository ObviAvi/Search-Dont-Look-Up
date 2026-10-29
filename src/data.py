"""Loaders for the CodeScout benchmarks, eval rollouts, and SWE-smith pool."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

BENCHMARKS = {
    "verified": RAW / "SWE-bench_Verified-locagent" / "data" / "test-00000-of-00001.parquet",
    "pro": RAW / "SWE-bench_Pro-locagent" / "data" / "test-00000-of-00001.parquet",
    "swe_smith": RAW / "SWE-smith-py-code-search" / "data" / "train-00000-of-00001.parquet",
}

# benchmark key -> split name used in CodeScout_Eval_Rollouts
ROLLOUT_SPLITS = {"verified": "swe_bench_verified", "pro": "swe_bench_pro"}
ROLLOUTS = RAW / "CodeScout_Eval_Rollouts" / "data"
TRAIN_ROLLOUTS = RAW / "CodeScout_Training_Rollouts"


def as_list(x) -> list:
    return [] if x is None else list(x)


@dataclass(frozen=True)
class Gold:
    files: frozenset
    modules: frozenset
    entities: frozenset


def parse_gold(file_changes) -> Gold:
    """Same extraction as CodeScout's multilevel_localization_f1_reward: edited_* only, added_* ignored."""
    files, modules, entities = set(), set(), set()
    for change in as_list(file_changes):
        files.add(change["file"])
        changes = change.get("changes") or {}
        modules.update(as_list(changes.get("edited_modules")))
        entities.update(as_list(changes.get("edited_entities")))
    return Gold(frozenset(files), frozenset(modules), frozenset(entities))


def load_benchmark(name: str) -> pd.DataFrame:
    df = pd.read_parquet(BENCHMARKS[name])
    df["gold"] = df.file_changes.map(parse_gold)
    df.index = df.instance_id.rename(None)
    return df


def rollout_setups() -> list[str]:
    return sorted(p.name for p in ROLLOUTS.iterdir() if p.is_dir())


def load_rollouts(setup: str, benchmark: str, columns=("instance_id", "prediction")) -> pd.DataFrame:
    path = ROLLOUTS / setup / f"{ROLLOUT_SPLITS[benchmark]}-00000-of-00001.parquet"
    return pd.read_parquet(path, columns=list(columns))
