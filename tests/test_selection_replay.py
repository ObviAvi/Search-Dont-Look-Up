from src.data import Gold
from src.selection_replay import extract_candidates, name_words, replay

FOOT = "\n[The command completed with exit code 0.]\n[Command finished with exit code 0]"


def call(cmd, out):
    return {"name": "terminal", "cmd": cmd, "out": out + FOOT}


FILE = """import os

class Foo(Base):
    x = 1

    def bar(self):
        return helper()

    def baz(self):
        def inner():
            pass
        return inner

def helper():
    return 2
"""


def test_full_read_qualifies_methods_and_nested():
    c = extract_candidates([call("cat pkg/mod.py", FILE)])
    assert set(c) == {("pkg/mod.py", "Foo.bar"), ("pkg/mod.py", "Foo.baz"), ("pkg/mod.py", "helper")}


def test_partial_read_uses_line_numbers_from_other_outputs():
    # Lines 6-9 only: the class header comes from an earlier grep -n.
    part = "\n".join(FILE.splitlines()[5:9])
    calls = [call("rg -n 'class ' pkg/mod.py", "3:class Foo(Base):"), call("sed -n '6,9p' pkg/mod.py", part)]
    c = extract_candidates(calls)
    assert ("pkg/mod.py", "Foo.bar") in c and ("pkg/mod.py", "Foo.baz") in c


def test_unknown_class_and_multifile_grep():
    out = "pkg/a.py:10:    def run(self):\npkg/b.py:3:def run(x):"
    c = extract_candidates([call("rg -n 'def run' pkg", out)])
    assert set(c) == {("pkg/a.py", "?.run"), ("pkg/b.py", "run")}
    assert all(x.def_hit_named for x in c.values())


def test_rg_heading_mode():
    out = "pkg/a.py\n10:    def run(self):\n\npkg/b.py\n3:def run(x):\n4-    return x"
    c = extract_candidates([call("rg -n -A1 'run' -t py", out)])
    assert set(c) == {("pkg/a.py", "?.run"), ("pkg/b.py", "run")}
    assert c[("pkg/b.py", "run")].def_hit_named


def test_body_hit_marks_search_hit():
    calls = [call("cat pkg/mod.py", FILE), call("rg -n 'helper' pkg/mod.py", "7:        return helper()")]
    c = extract_candidates(calls)
    assert c[("pkg/mod.py", "Foo.bar")].search_hit
    assert not c[("pkg/mod.py", "Foo.baz")].search_hit
    assert len(c[("pkg/mod.py", "Foo.bar")].calls) == 1


def test_context_lines_are_not_hits():
    out = "pkg/b.py-2-\npkg/b.py:3:def run(x):\npkg/b.py-4-    return x"
    c = extract_candidates([call("rg -n -C1 'stuff' pkg", out)])
    assert c[("pkg/b.py", "run")].search_hit and not c[("pkg/b.py", "run")].def_hit_named


def test_replay_skips_requalified_submissions():
    gold = Gold(frozenset({"pkg/mod.py"}), frozenset(), frozenset({"pkg/mod.py:Foo.baz"}))
    locs = [{"file": "pkg/mod.py", "class_name": "", "function_name": "bar"}]  # wrong qualifier for Foo.bar
    rows, gold_rows = replay([call("cat pkg/mod.py", FILE)], locs, "baz breaks", gold)
    by = {r["rule"]: r for r in rows}
    # Foo.bar is not re-added under its right name; Foo.baz and helper are.
    assert by["all_seen"]["n_added"] == 2 and by["all_seen"]["n_added_gold"] == 1
    assert gold_rows[0]["on_list"] and gold_rows[0]["pick_all_seen"]


def test_name_words():
    assert name_words("_parseHTTPHeader") == {"parse", "http", "header"}
    assert name_words("get_value") == set()
