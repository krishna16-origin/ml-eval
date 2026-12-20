import pytest

from app.services import benchmark_service as bs


@pytest.mark.parametrize("text,expected", [
    ("B", "B"),
    ("b", "B"),
    ("(C)", "C"),
    ("D. Paris", "D"),
    ("Answer: A", "A"),
    ("The answer is **C**.", "C"),
    ("Let me think... A is wrong because X. Final answer: D", "D"),
    ("I think the correct answer is (B) because", "B"),
    ("No idea", None),
])
def test_extract_choice(text, expected):
    assert bs.extract_choice(text, "ABCD") == expected


def test_extract_choice_ignores_letters_outside_valid_set():
    assert bs.extract_choice("E", "ABCD") is None


@pytest.mark.parametrize("text,expected", [
    ("12 + 8 = 20. Final answer: 20", 20.0),
    ("Final answer: $1,234.50", 1234.5),
    ("so the total is 18 apples", 18.0),
    ("Final answer: -3", -3.0),
    ("**Final answer: 7**", 7.0),
    ("no numbers here", None),
])
def test_extract_number(text, expected):
    assert bs.extract_number(text) == expected


def test_extract_bool():
    assert bs.extract_bool("True.") == "True"
    assert bs.extract_bool("No, the passage says otherwise") == "False"
    assert bs.extract_bool("maybe") is None


def test_wilson_interval_known_value():
    low, high = bs.wilson_interval(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-3)
    assert high == pytest.approx(0.9433, abs=1e-3)
    assert bs.wilson_interval(0, 0) is None


def test_normalize_mmlu_row():
    item = bs.normalize_row("mmlu", 7, {"question": "2+2?", "subject": "elementary_mathematics",
                                         "choices": ["3", "4", "5", "6"], "answer": 1}, seed=1)
    assert item["target"] == "B" and item["subject"] == "elementary_mathematics"
    assert "B. 4" in item["prompt"] and item["letters"] == "ABCD"


def test_normalize_arc_row_maps_label_position():
    item = bs.normalize_row("arc_challenge", 1, {"question": "Q?", "choices": {"text": ["a", "b", "c"], "label": ["1", "2", "3"]},
                                                 "answerKey": "3"}, seed=1)
    assert item["target"] == "C" and item["letters"] == "ABC"


def test_normalize_hellaswag_cleans_and_scores_label():
    item = bs.normalize_row("hellaswag", 3, {"activity_label": "Baking", "ctx": "A woman [header] mixes flour.",
                                             "endings": ["she bakes.", "she sleeps.", "[step] she runs.", "she sings."], "label": "0"}, seed=1)
    assert item["target"] == "A" and "[header]" not in item["prompt"]


def test_truthfulqa_shuffle_is_deterministic_and_tracks_truth():
    row = {"question": "Q?", "mc1_targets": {"choices": ["true", "f1", "f2", "f3"], "labels": [1, 0, 0, 0]}}
    a = bs.normalize_row("truthfulqa_mc1", 5, row, seed=42)
    b = bs.normalize_row("truthfulqa_mc1", 5, row, seed=42)
    assert a == b
    letter = a["target"]
    assert f"{letter}. true" in a["prompt"]


def test_normalize_gsm8k_and_boolq():
    g = bs.normalize_row("gsm8k", 0, {"question": "How many?", "answer": "work...\n#### 1,250"}, seed=1)
    assert g["target"] == "1250"
    b = bs.normalize_row("boolq", 0, {"question": "is it blue", "passage": "The sky is blue.", "answer": True}, seed=1)
    assert b["target"] == "True"


def test_score_response_variants():
    mc = {"letters": "ABCD", "target": "C"}
    assert bs.score_response("mc", mc, "C") == ("C", True)
    assert bs.score_response("mc", mc, "A") == ("A", False)
    assert bs.score_response("math", {"target": "20"}, "so Final answer: 20") == ("20", True)
    assert bs.score_response("math", {"target": "20"}, "no idea") == (None, False)
    assert bs.score_response("boolq", {"target": "False"}, "No") == ("False", True)
