import dataset
import eda
from model import Model
from baseline import Baseline
from metrics import hit_at_k


def main():
    dir = "data/sessions.jsonl"
    data = dataset.Dataset(dir)

    analyse = eda.Eda(data.sessions, data.graph,
                      data.goods, data.transitions)
    analyse.analyse()

    train_sessions, test_targets = Model.train_test_split(data.sessions)

    baseline = Baseline()
    baseline.fit(train_sessions)

    baseline_recs = [baseline.recommend(k=10)] * len(test_targets)
    baseline_score = hit_at_k(baseline_recs, test_targets, k=10)

    print(f"\nBaseline (топ-10 популярных) Hit@10: {baseline_score:.4f}")

    model = Model()
    model.fit(train_sessions)

    model_recs = model.recommend_batch(train_sessions, k=10)
    model_score = hit_at_k(model_recs, test_targets, k=10)
    print(f"Model (граф переходов)       Hit@10: {model_score:.4f}")


if __name__ == "__main__":
    main()
