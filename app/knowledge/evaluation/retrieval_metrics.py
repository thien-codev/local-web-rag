def precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Calculate the proportion of the top K results that are relevant."""
    if k < 1:
        raise ValueError("k must be greater than zero")

    top_k = retrieved_ids[:k]
    return sum(chunk_id in relevant_ids for chunk_id in top_k) / k


def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Calculate the proportion of known relevant chunks retrieved in top K."""
    if k < 1:
        raise ValueError("k must be greater than zero")

    if not relevant_ids:
        return 0.0

    top_k = retrieved_ids[:k]
    relevant_retrieved = sum(
        chunk_id in relevant_ids for chunk_id in top_k
    )

    return relevant_retrieved / len(relevant_ids)


def reciprocal_rank(
    retrieved_ids: list[str],
    relevant_ids: set[str],
) -> float:
    """Return the reciprocal rank of the first relevant result."""
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def mean_reciprocal_rank(
    query_results: list[list[str]],
    relevant_by_query: list[set[str]],
) -> float:
    """Calculate MRR across multiple queries."""
    if len(query_results) != len(relevant_by_query):
        raise ValueError(
            "Query results and relevance labels must have equal lengths"
        )

    if not query_results:
        return 0.0

    reciprocal_ranks = [
        reciprocal_rank(retrieved, relevant)
        for retrieved, relevant in zip(
            query_results,
            relevant_by_query,
        )
    ]

    return sum(reciprocal_ranks) / len(reciprocal_ranks)
