from src.costs import episode_costs
from src.name_only import DOTTED, TEST_PATH, as_prediction, issue_names, predict


def test_code_mode_keeps_only_code_like_words():
    text = "Calling `filter` breaks. The where clause in QuerySet.get_or_create( and parse_args fail. Also simpleWord."
    names = issue_names(text, "code")
    assert {"filter", "get_or_create", "parse_args", "simpleWord"} <= names
    assert "where" not in names and "Calling" not in names and "clause" not in names
    assert "where" in issue_names(text, "any")


def test_predict_respects_k_and_dotted():
    defs = {"save": {"a.py:Model.save", "b.py:Form.save", "c.py:save"}, "clean": {"a.py:Model.clean"}}
    assert predict("clean and save", defs, {"clean", "save"}, k=1) == ["a.py:Model.clean"]
    assert len(predict("clean and save", defs, {"clean", "save"}, k=3)) == 4
    assert predict("Form.save is wrong", defs, set(), k=1) == ["b.py:Form.save"]


def test_dotted_and_test_paths():
    assert DOTTED.findall("x = QuerySet.filter(1); obj.method") == [("QuerySet", "filter")]
    assert TEST_PATH.search("django/tests/foo.py") and TEST_PATH.search("pkg/test_x.py")
    assert not TEST_PATH.search("src/_pytest/python.py")


def test_as_prediction_modules():
    p = as_prediction(["a.py:Model.save", "b.py:helper"])
    assert p["modules"] == ["a.py:Model", "b.py:helper"] and p["files"] == ["a.py", "b.py"]


def test_episode_costs_counts():
    call = lambda name: {"function": {"name": name, "arguments": "{}"}}  # noqa: E731
    msgs = {"messages": [
        {"role": "system"}, {"role": "user"},
        {"role": "assistant", "tool_calls": [call("terminal"), call("terminal")]},
        {"role": "tool"}, {"role": "tool"},
        {"role": "assistant", "tool_calls": [call("localization_finish")]},
        {"role": "tool"},
    ]}
    metrics = {"token_usages": [{"prompt_tokens": 100, "completion_tokens": 10},
                                {"prompt_tokens": 300, "completion_tokens": 5}],
               "response_latencies": [{"latency": 1.0}, {"latency": 2.0}]}
    c = episode_costs(msgs, metrics)
    assert (c["turns"], c["tool_calls"], c["terminal_calls"], c["submitted"]) == (2, 3, 2, True)
    assert (c["prompt_tokens"], c["completion_tokens"], c["final_context"], c["peak_context"]) == (400, 15, 305, 305)
