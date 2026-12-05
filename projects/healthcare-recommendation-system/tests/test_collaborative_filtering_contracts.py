from __future__ import annotations

import ast
from pathlib import Path


SOURCE = Path(__file__).parents[1] / "src" / "models" / "collaborative_filtering.py"


def _backfill_helper():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_candidate_count_for_backfill"
    )
    namespace: dict[str, object] = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["_candidate_count_for_backfill"]


def test_candidate_count_backfills_seen_items_without_exceeding_catalog():
    helper = _backfill_helper()

    assert helper(10, 0, 100) == 10
    assert helper(10, 7, 100) == 17
    assert helper(10, 99, 30) == 30


def test_candidate_count_rejects_invalid_contracts():
    helper = _backfill_helper()

    for args in ((0, 1, 10), (10, -1, 10), (10, 1, 0)):
        try:
            helper(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for args={args}")


def test_prediction_builder_uses_backfill_candidate_count():
    source = SOURCE.read_text(encoding="utf-8")

    assert "candidate_k = _candidate_count_for_backfill" in source
    assert "recommendForAllUsers(candidate_k)" in source
    assert "array_except(transform(recommendations, x -> x.med_idx), seen_items)" in source
