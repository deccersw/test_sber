import dataset
import eda


def main():
    dir = "data/sessions.jsonl"
    data = dataset.Dataset(dir)

    sessisons = data.sessions
    transitions = data.transitions

    analyse = eda.Eda(sessisons, transitions)
    analyse.analyse()
    # data.print_sessions()
    # data.print_transitions()


if __name__ == "__main__":
    main()
