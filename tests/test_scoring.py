import numpy as np
import pytest

from src.data import parse_gold
from src.scoring import prf, score_prediction

FILE_CHANGES = np.array([
    {"file": "a.py", "changes": {"edited_entities": np.array(["a.py:C.m", "a.py:f"]), "edited_modules": np.array(["a.py:C", "a.py:f"]),
                                 "added_entities": np.array(["a.py:new"]), "added_modules": None}},
    {"file": "b.py", "changes": {"edited_entities": None, "edited_modules": None, "added_entities": None, "added_modules": None}},
], dtype=object)


def test_parse_gold_ignores_added():
    g = parse_gold(FILE_CHANGES)
    assert g.files == {"a.py", "b.py"}
    assert g.modules == {"a.py:C", "a.py:f"}
    assert g.entities == {"a.py:C.m", "a.py:f"}


def test_parse_gold_none():
    assert parse_gold(None).entities == frozenset()


def test_prf():
    assert prf(["x", "y"], ["x"]) == pytest.approx((0.5, 1.0, 2 / 3))
    assert prf([], ["x"]) == (0.0, 0.0, 0.0)
    assert prf(["x"], []) == (0.0, 0.0, 0.0)  # CodeScout: empty gold scores 0


def test_score_prediction_unfinished():
    s = score_prediction(None, parse_gold(FILE_CHANGES))
    assert all(v == 0.0 for v in s.values())


def test_score_prediction():
    pred = {"files": np.array(["a.py"]), "modules": np.array(["a.py:C"]), "entities": np.array(["a.py:C.m", "a.py:g"])}
    s = score_prediction(pred, parse_gold(FILE_CHANGES))
    assert (s["file_p"], s["file_r"]) == (1.0, 0.5)
    assert (s["module_p"], s["module_r"]) == (1.0, 0.5)
    assert (s["function_p"], s["function_r"]) == (0.5, 0.5)
