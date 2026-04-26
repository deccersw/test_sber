import json


class Dataset:
    def __download_sessions(self, dir: str) -> list:
        sessions = []
        with open(dir) as f:
            for line in f:
                line = line.strip()
                sessions.append(json.loads(line))
        return sessions

    def __init__(self, dir: str) -> None:
        self.sessions = self.__download_sessions(dir)

    def print(self) -> None:
        for i in self.sessions:
            print(i)
