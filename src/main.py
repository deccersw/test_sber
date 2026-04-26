import dataset


def main():
    dir = "test_sber/data/sessions.jsonl"
    data = dataset.Dataset(dir)
    data.print()


if __name__ == "__main__":
    main()
