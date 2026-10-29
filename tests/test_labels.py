from src.labels import count_bucket, leaked_names, unqualified


def test_unqualified():
    assert unqualified("django/utils/dateparse.py:parse_date") == "parse_date"
    assert unqualified("pkg/mod.py:Class.method") == "method"


def test_proposal_example_is_leaky():
    text = "parse_date two digit year check is incorrect"
    assert leaked_names(text, ["django/utils/dateparse.py:parse_date"]) == ["parse_date"]


def test_whole_word_only():
    ents = ["m.py:parse"]
    assert leaked_names("call parse_date here", ents) == []
    assert leaked_names("call _parse here", ents) == []
    assert leaked_names("call obj.parse() here", ents) == ["parse"]


def test_short_names_ignored():
    assert leaked_names("the get method fails", ["m.py:C.get"]) == []
    assert leaked_names("the save method fails", ["m.py:C.save"]) == ["save"]


def test_case_sensitive():
    assert leaked_names("Parse fails", ["m.py:parse"]) == []


def test_count_bucket():
    assert [count_bucket(n) for n in (0, 1, 2, 3, 4, 9)] == ["0", "1", "2-3", "2-3", "4+", "4+"]
