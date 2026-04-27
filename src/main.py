import dataset
import eda


def main():
    dir = "data/sessions.jsonl"
    data = dataset.Dataset(dir)
    # print(data.graph)
    # for item in data.graph.items():
    #     print(item)
    analyse = eda.Eda(data.sessions, data.graph,
                      data.goods, data.transitions)
    analyse.analyse()


if __name__ == "__main__":
    main()
