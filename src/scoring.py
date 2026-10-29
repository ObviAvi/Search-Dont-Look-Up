"""Localization metrics. F1 matches CodeScout's compute_file_f1_score (0 when gold is empty)."""

from .data import Gold, as_list

LEVELS = ("file", "module", "function")


def prf(pred, gold) -> tuple[float, float, float]:
    pred, gold = set(pred), set(gold)
    if not gold:
        return 0.0, 0.0, 0.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0, 0.0, 0.0
    p, r = tp / len(pred), tp / len(gold)
    return p, r, 2 * p * r / (p + r)


def score_prediction(prediction, gold: Gold) -> dict[str, float]:
    """prediction is the stored rollout dict with 'files', 'modules', 'entities' (None if the agent never finished)."""
    prediction = prediction or {}
    pairs = {
        "file": (as_list(prediction.get("files")), gold.files),
        "module": (as_list(prediction.get("modules")), gold.modules),
        "function": (as_list(prediction.get("entities")), gold.entities),
    }
    out = {}
    for level, (pred, g) in pairs.items():
        out[f"{level}_p"], out[f"{level}_r"], out[f"{level}_f1"] = prf(pred, g)
    return out


ZERO = {f"{lvl}_{m}": 0.0 for lvl in LEVELS for m in ("p", "r", "f1")}
