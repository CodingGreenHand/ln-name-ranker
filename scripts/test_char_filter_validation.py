from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm_char_filter import _build_scored_rows, _validate_batch_response, normalize_char_category  # noqa: E402
from src.llm_char_filter import SourceCharRecord  # noqa: E402


def make_item(
    char: str,
    *,
    name_suitability=8,
    idol_fit=8,
    risk=2,
    category="good",
    risk_tags=None,
    reason="常见名用字",
):
    return {
        "char": char,
        "name_suitability": name_suitability,
        "idol_fit": idol_fit,
        "risk": risk,
        "category": category,
        "risk_tags": [] if risk_tags is None else risk_tags,
        "reason": reason,
    }


def make_payload(items):
    return {"response_json": {"items": items}}


def assert_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def test_normal_return() -> None:
    payload = make_payload([make_item("莉"), make_item("雷", category="soft_penalty", risk=5)])
    items, warnings, missing = _validate_batch_response(1, ["莉", "雷"], payload)
    assert_true(len(items) == 2, "normal return should keep both items")
    assert_true(not warnings, "normal return should not warn")
    assert_true(not missing, "normal return should not miss chars")


def test_missing_input_char() -> None:
    payload = make_payload([make_item("莉")])
    items, warnings, missing = _validate_batch_response(1, ["莉", "雷"], payload)
    assert_true(len(items) == 1, "missing-char case should keep valid item")
    assert_true(missing == ["雷"], "missing-char case should report the absent char")
    assert_true(not warnings, "missing-char case should not warn for omitted items")


def test_extra_input_char() -> None:
    payload = make_payload([make_item("莉"), make_item("花")])
    items, warnings, missing = _validate_batch_response(1, ["莉"], payload)
    assert_true(len(items) == 1, "extra-char case should keep in-batch item only")
    assert_true(not missing, "extra-char case should not mark missing when valid item exists")
    assert_true(any("not in this batch" in warning for warning in warnings), "extra-char case should warn")


def test_string_scores_are_coerced() -> None:
    payload = make_payload(
        [make_item("莉", name_suitability="9", idol_fit="8", risk="1", reason="字符串分数可解析")]
    )
    items, warnings, missing = _validate_batch_response(1, ["莉"], payload)
    assert_true(not warnings and not missing, "string-score case should still validate")
    assert_true(items[0]["name_suitability"] == 9.0, "name_suitability should be coerced to float")
    assert_true(items[0]["idol_fit"] == 8.0, "idol_fit should be coerced to float")
    assert_true(items[0]["risk"] == 1.0, "risk should be coerced to float")


def test_string_risk_tags_are_coerced() -> None:
    payload = make_payload([make_item("莉", risk_tags="柔和;常见/偶像感")])
    items, warnings, missing = _validate_batch_response(1, ["莉"], payload)
    assert_true(not warnings and not missing, "string risk_tags should still validate")
    assert_true(items[0]["risk_tags"] == ["柔和", "常见", "偶像感"], "risk_tags string should split to list")


def test_invalid_category_is_rejected() -> None:
    payload = make_payload([make_item("莉", category="maybe")])
    items, warnings, missing = _validate_batch_response(1, ["莉"], payload)
    assert_true(not items, "invalid category should be rejected")
    assert_true(missing == ["莉"], "invalid category should count as missing score")
    assert_true(any("is not one of" in warning for warning in warnings), "invalid category should warn")


def test_out_of_range_score_is_rejected() -> None:
    payload = make_payload([make_item("莉", risk=11)])
    items, warnings, missing = _validate_batch_response(1, ["莉"], payload)
    assert_true(not items, "out-of-range score should be rejected")
    assert_true(missing == ["莉"], "out-of-range score should count as missing")
    assert_true(any("must be between 0 and 10" in warning for warning in warnings), "out-of-range score should warn")


def test_top_level_not_items_raises() -> None:
    payload = {"response_json": {"oops": []}}
    try:
        _validate_batch_response(1, ["莉"], payload)
    except ValueError as exc:
        assert_true("items must be a list" in str(exc), "top-level mismatch should raise clear error")
        return
    raise AssertionError("top-level mismatch should raise ValueError")


def test_normalization_and_uncertain() -> None:
    source_map = {
        "莉": SourceCharRecord(char="莉", source_initials=["l"], pinyin_candidates=["li"]),
        "雷": SourceCharRecord(char="雷", source_initials=["l"], pinyin_candidates=["lei"]),
    }
    rows = _build_scored_rows(
        [
            {
                "char": "莉",
                "name_suitability": 9.0,
                "idol_fit": 9.0,
                "risk": 1.0,
                "category": "good",
                "risk_tags": [],
                "reason": "常见女性名用字",
            },
            {
                "char": "雷",
                "name_suitability": 5.0,
                "idol_fit": 4.0,
                "risk": 4.0,
                "category": "good",
                "risk_tags": ["刚硬"],
                "reason": "用于女性名需谨慎",
            },
        ],
        source_map,
    )
    assert_true(rows[0]["final_category"] == "good", "good row should stay good")
    assert_true(rows[0]["uncertain"] is False, "clear good row should not be uncertain")
    assert_true(rows[1]["final_category"] == "soft_penalty", "threshold row should downgrade")
    assert_true(rows[1]["uncertain"] is True, "threshold row should be uncertain")
    assert_true(
        normalize_char_category({"category": "soft_penalty", "name_suitability": 9, "risk": 1})
        == "soft_penalty",
        "soft_penalty label should remain soft_penalty",
    )


def main() -> None:
    tests = [
        test_normal_return,
        test_missing_input_char,
        test_extra_input_char,
        test_string_scores_are_coerced,
        test_string_risk_tags_are_coerced,
        test_invalid_category_is_rejected,
        test_out_of_range_score_is_rejected,
        test_top_level_not_items_raises,
        test_normalization_and_uncertain,
    ]

    for test in tests:
        test()
        print(f"PASS {test.__name__}")

    print(f"All validation fixture tests passed: {len(tests)}")


if __name__ == "__main__":
    main()
