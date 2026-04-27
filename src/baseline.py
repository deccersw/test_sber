from collections import Counter


class Baseline:

    def __init__(self) -> None:
        self.__top_items: list[int] = []

    def fit(self, train_sessions: list[list[int]]) -> None:
        counter = Counter()
        for session in train_sessions:
            for item in session:
                counter[item] += 1
        self.__top_items = [
            item for item, _ in counter.most_common()
        ]

    def recommend(self, k: int = 10) -> list[int]:
        return self.__top_items[:k]

    @property
    def top_items(self) -> list[int]:
        return self.__top_items
