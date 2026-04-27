def hit_at_k(recommendations: list[list[int]], true_items: list[int],
             k: int = 10) -> float:
    if len(recommendations) != len(true_items):
        raise ValueError(
            "Длины recommendations и true_items должны совпадать"
        )

    if not recommendations:
        return 0.0

    hits = 0
    for recs, true_item in zip(recommendations, true_items):
        if true_item in recs[:k]:
            hits += 1

    return hits / len(true_items)
