import json
from itertools import pairwise
from collections import defaultdict, Counter


class Dataset:
    def __download_sessions(self, dir: str) -> list:
        sessions = []
        with open(dir) as f:
            for line in f:
                line = line.strip()
                sessions.append(json.loads(line))
        return sessions

    def __goods(self) -> Counter:
        goods = Counter()
        for sesion in self.sessions:
            for good in sesion:
                goods[good] += 1
        return goods

    def __graph(self) -> defaultdict:
        transitions = defaultdict(Counter)

        for session in self.sessions:
            for i, j in pairwise(session):
                transitions[i][j] += 1
        self.__transitions = transitions
        graph = defaultdict()

        for state, counter in transitions.items():
            total = sum(counter.values())
            graph[state] = defaultdict(float,
                                       {
                                           next_state: count / total
                                           for next_state,
                                           count in counter.items()
                                       })
        return graph

    def __init__(self, dir: str) -> None:
        self.__sessions = self.__download_sessions(dir)
        self.__goods = self.__goods()
        self.__graph = self.__graph()

    @property
    def sessions(self) -> list:
        return self.__sessions

    @property
    def graph(self) -> defaultdict:
        return self.__graph

    @property
    def goods(self) -> Counter:
        return self.__goods

    @property
    def transitions(self) -> defaultdict:
        return self.__transitions
