from itertools import pairwise
from collections import defaultdict, Counter

from baseline import Baseline


class Model:
    def __init__(self) -> None:
        self.__graph: defaultdict = defaultdict(dict)
        self.__baseline = Baseline()
        self.__train_sessions: list[list[int]] = []
        self.__test_targets: list[int] = []

    @staticmethod
    def train_test_split(
        sessions: list[list[int]],
    ) -> tuple[list[list[int]], list[int]]:
        train_sessions = []
        test_targets = []
        for session in sessions:
            train_sessions.append(session[:-1])
            test_targets.append(session[-1])
        return train_sessions, test_targets

    def fit(self, train_sessions: list[list[int]]) -> None:
        transitions = defaultdict(Counter)

        for session in train_sessions:
            for i, j in pairwise(session):
                transitions[i][j] += 1

        graph = defaultdict(dict)
        for state, counter in transitions.items():
            total = sum(counter.values())
            graph[state] = {
                next_state: count / total
                for next_state, count in counter.items()
            }

        self.__graph = graph
        self.__baseline.fit(train_sessions)

    def recommend(self, last_item: int, k: int = 10) -> list[int]:
        candidates = []

        if last_item in self.__graph:
            neighbors = self.__graph[last_item]
            sorted_neighbors = sorted(
                neighbors.items(),
                key=lambda x: x[1],
                reverse=True,
            )
            candidates = [item for item, _ in sorted_neighbors]

        if len(candidates) < k:
            seen = set(candidates)
            for item in self.__baseline.top_items:
                if item not in seen:
                    candidates.append(item)
                    seen.add(item)
                if len(candidates) == k:
                    break

        return candidates

    def recommend_batch(self, train_sessions: list[list[int]],
                        k: int = 10) -> list[list[int]]:
        recommendations = []
        for session in train_sessions:
            last_item = session[-1]
            recommendations.append(self.recommend(last_item, k))
        return recommendations

    @property
    def graph(self) -> defaultdict:
        return self.__graph
