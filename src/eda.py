from collections import defaultdict, Counter
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


class Eda:
    def __init__(self, dataset: list, graph,
                 goods: defaultdict, transitions: defaultdict) -> None:
        self.dataset = dataset
        self.graph = graph
        self.goods = goods
        self.transitions = transitions

    def analyse(self) -> None:
        self.df = pd.DataFrame(self.dataset)
        self.df["session_length"] = self.df.notna().sum(axis=1)
        self.__print_sessions_info()
        self.__print_goods_info()
        self.__print_graph_info()

    def __print_goods_info(self) -> None:
        print(f'Число уникальных товаров: {len(self.goods)}')
        print('10 популярных товаров:')
        for i in self.goods.most_common(10):
            print(i)
        print('10 товаров с самой низкой популярностью:')
        for i in sorted(self.goods.items(), key=lambda x: x[1])[:10]:
            print(i)
        self.__print_log_log_goods()

    def __print_sessions_info(self) -> None:
        self.__print_shape()

        counter1 = Counter(self.df.iloc[:, 0])
        print(counter1.most_common(5))

        counter2 = Counter(x[-1] for x in self.dataset)
        print(counter2.most_common(5))

        max_session = self.df["session_length"].max()
        min_session = self.df["session_length"].min()
        self.max_session = max_session
        self.min_session = min_session
        mean_session = round(self.df["session_length"].mean(), 2)
        mode_session = self.df["session_length"].mode()[0]

        print(f'Максимальное кол-во кликов в сессии {max_session}\n\
Минимальное кол-во кликов в сессии {min_session}\n\
Среднее кол-во кликов в сессии {mean_session}\n\
Мода кол-ва кликов в сессии {mode_session}')

        self.__print_hist_len_sessions()
        self.__print_box_sessions()

    def __print_graph_info(self) -> None:
        count = 0
        for item in self.graph.items():
            count += item[1].get(item[0], 0)
        print(f'Кол-во пар вида товар А -> товар А: {count}')

        count = 0
        for items in self.dataset:
            count += len(set(items)) < len(items)
        print(
            f'Кол-во сессий, в которых есть циклы вида товар А -> ...\
 -> товар А: {count}')

        self.__scored_probabilities()

        self.__print_log_log_sessions()

    def __scored_probabilities(self) -> None:

        probabilities = []
        for item in self.graph.items():
            for b in item[1].items():
                probabilities.append([item[0], b[0], b[1]])
        probabilities = sorted(probabilities, key=lambda x: x[2])

        print(probabilities[:10])
        print(probabilities[-10:])

        probs = [p for _, _, p in probabilities]

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(probs, bins=50, edgecolor='black', alpha=0.7)
        ax.set_xlabel('P(j | i)')
        ax.set_ylabel('Число рёбер (log)')
        ax.set_yscale('log')
        ax.set_title('Распределение вероятностей переходов')
        ax.grid(alpha=0.3)

        plt.show()

    def __print_shape(self) -> None:
        shape = self.df.shape
        print(f'Датасет: {shape[0]} записей')

    def __print_hist_len_sessions(self) -> None:
        plt.figure(figsize=(8, 5))
        sns.histplot(data=self.df["session_length"],
                     bins=self.max_session, binwidth=1)
        plt.xticks(np.arange(0, 21, 1))
        plt.show()

    def __print_log_log_goods(self) -> None:
        sorted_freqs = sorted(self.goods.values(), reverse=True)
        ranks = range(1, len(sorted_freqs) + 1)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].loglog(ranks, sorted_freqs, marker='.',
                       linestyle='none', alpha=0.5)
        axes[0].set_xlabel('Ранг товара')
        axes[0].set_ylabel('Число просмотров')
        axes[0].set_title('Распределение частот (log-log)')
        axes[0].grid(True, which='both', alpha=0.3)

        cumulative = np.cumsum(sorted_freqs) / sum(sorted_freqs)
        axes[1].plot(ranks, cumulative)
        axes[1].axhline(0.8, color='red', linestyle='--', alpha=0.5)
        axes[1].set_xlabel('Ранг товара')
        axes[1].set_ylabel('Кумулятивная доля просмотров')
        axes[1].set_title('Парето-кривая')
        axes[1].grid(alpha=0.3)

        fig.tight_layout()
        plt.show()

    def __print_log_log_sessions(self) -> None:
        out_degrees = [len(x) for x in self.transitions.values()]
        sorted_degrees = sorted(out_degrees, reverse=True)
        print(f'Максимальное число исходящих товаров: {sorted_degrees[0]}')
        print(f'Минимальное число исходящих товаров: {sorted_degrees[-1]}')
        ranks = range(1, len(sorted_degrees) + 1)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.loglog(ranks, sorted_degrees, marker='.',
                  linestyle='none', alpha=0.5)
        ax.set_xlabel('Ранг товара (по out-degree)')
        ax.set_ylabel('Out-degree (число уникальных соседей)')
        ax.set_title('Распределение out-degree вершин (log-log)')
        ax.grid(True, which='both', alpha=0.3)
        plt.show()

    def __print_box_sessions(self) -> None:
        plt.figure(figsize=(5, 8))
        sns.boxplot(data=self.df["session_length"])
        plt.show()
