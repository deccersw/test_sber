import dataset
import eda


def main():
    dir = "data/sessions.jsonl"
    data = dataset.Dataset(dir)
    print(data.sessions)
    analyse = eda.Eda(data.sessions, data.transitions,
                      data.goods, data.transitions)
    analyse.analyse()


if __name__ == "__main__":
    main()
