import pytest

from app.knowledge.evaluation.retrieval_metrics import (
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_precision_at_k():
    retrieved = ["a", "b", "c", "d"]
    relevant = {"a", "c", "e"}

    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)


def test_recall_at_k():
    retrieved = ["a", "b", "c", "d"]
    relevant = {"a", "c", "e"}

    assert recall_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)


def test_reciprocal_rank():
    retrieved = ["a", "b", "c", "d"]
    relevant = {"c", "d"}

    assert reciprocal_rank(retrieved, relevant) == pytest.approx(1 / 3)


def test_reciprocal_rank_returns_zero_when_no_relevant_result():
    assert reciprocal_rank(["a", "b"], {"c"}) == 0.0


def test_mean_reciprocal_rank():
    query_results = [
        ["a", "b", "c"],
        ["x", "y", "z"],
        ["m", "n", "z"],
    ]
    relevant_by_query = [
        {"a"},
        {"y"},
        {"z"},
    ]

    expected = (1.0 + 0.5 + (1 / 3)) / 3

    assert mean_reciprocal_rank(
        query_results,
        relevant_by_query,
    ) == pytest.approx(expected)


def test_mean_reciprocal_rank_rejects_mismatched_inputs():
    with pytest.raises(ValueError, match="equal lengths"):
        mean_reciprocal_rank([["a"]], [])


def test_precision_rejects_invalid_k():
    with pytest.raises(ValueError, match="greater than zero"):
        precision_at_k(["a"], {"a"}, 0)


def test_recall_returns_zero_for_empty_ground_truth():
    assert recall_at_k(["a", "b"], set(), 2) == 0.0
