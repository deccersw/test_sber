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

    def __transitions(self) -> defaultdict:
        transitions = defaultdict(Counter)
        for session in self.sessions:
            for i, j in pairwise(session):
                transitions[i][j] += 1
        return transitions

    def __init__(self, dir: str) -> None:
        self.__sessions = self.__download_sessions(dir)
        self.__transitions = self.__transitions()

    @property
    def sessions(self) -> list:
        return self.__sessions

    @property
    def transitions(self) -> defaultdict:
        return self.__transitions
