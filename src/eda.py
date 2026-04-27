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
        print(f'\n{"="*50}')
        print(f'  ТОВАРЫ')
        print(f'{"="*50}')
        print(f'  Уникальных товаров: {len(self.goods)}')

        print(f'\n  Топ-10 популярных:')
        for rank, (item, cnt) in enumerate(
                self.goods.most_common(10), 1):
            print(f'    {rank:>2}. товар {item:>3d}: {cnt:>4d} просмотров ')

        print(f'\n  Топ-10 редких:')
        for rank, (item, cnt) in enumerate(
                sorted(self.goods.items(), key=lambda x: x[1])[:10], 1):
            print(f'    {rank:>2}. товар {item:>3d}: {cnt:>4d} просмотров')

        self.__print_log_log_goods()

    def __print_sessions_info(self) -> None:
        print(f'{"="*50}')
        print(f'  СЕССИИ')
        print(f'{"="*50}')
        print(f'  Всего сессий: {len(self.dataset)}')

        max_session = self.df["session_length"].max()
        min_session = self.df["session_length"].min()
        self.max_session = max_session
        self.min_session = min_session
        mean_session = round(self.df["session_length"].mean(), 2)
        mode_session = self.df["session_length"].mode()[0]

        print(f'\n  Длина сессий:')
        print(f'    Мин:     {min_session}')
        print(f'    Макс:    {max_session}')
        print(f'    Среднее: {mean_session}')
        print(f'    Мода:    {mode_session}')

        counter1 = Counter(self.df.iloc[:, 0])
        print(f'\n  Топ-5 стартовых товаров:')
        for item, cnt in counter1.most_common(5):
            print(f'    товар {item:>3d}: {cnt:>3d} сессий '
                  f'({cnt / len(self.dataset) * 100:.1f}%)')

        counter2 = Counter(x[-1] for x in self.dataset)
        print(f'\n  Топ-5 финальных товаров:')
        for item, cnt in counter2.most_common(5):
            print(f'    товар {item:>3d}: {cnt:>3d} сессий '
                  f'({cnt / len(self.dataset) * 100:.1f}%)')

        self.__print_hist_len_sessions()
        self.__print_box_sessions()

    def __print_graph_info(self) -> None:
        print(f'\n{"="*50}')
        print(f'  ГРАФ ПЕРЕХОДОВ')
        print(f'{"="*50}')

        total_edges = sum(len(v) for v in self.graph.values())
        print(f'  Вершин: {len(self.graph)}')
        print(f'  Рёбер:  {total_edges}')

        count = 0
        for item in self.graph.items():
            count += item[1].get(item[0], 0)
        print(f'\n  Самопетли (A → A):  {int(count)}')

        count = 0
        for items in self.dataset:
            count += len(set(items)) < len(items)
        print(f'  Сессий с циклами (A → ... → A): '
              f'{count} ({count / len(self.dataset) * 100:.1f}%)')

        self.__scored_probabilities()
        self.__print_log_log_sessions()

    def __scored_probabilities(self) -> None:
        probabilities = []
        for item in self.graph.items():
            for b in item[1].items():
                probabilities.append([item[0], b[0], b[1]])
        probabilities = sorted(probabilities, key=lambda x: x[2])

        print(f'\n  Переходы с наименьшей вероятностью:')
        for src, dst, prob in probabilities[:5]:
            print(f'    {src:>3d} → {dst:>3d}: P = {prob:.6f}')

        print(f'\n  Переходы с наибольшей вероятностью:')
        for src, dst, prob in probabilities[-5:]:
            print(f'    {src:>3d} → {dst:>3d}: P = {prob:.4f}')

        probs = [p for _, _, p in probabilities]
        median_prob = np.median(probs)

        print(f'\n  Медиана P(j|i): {median_prob:.4f}')

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(probs, bins=50, edgecolor='black', alpha=0.7,
                color='#5B9BD5', label=f'Рёбра графа (n={len(probs)})')
        ax.axvline(median_prob, color='#E74C3C', linestyle='--',
                   linewidth=1.5,
                   label=f'Медиана = {median_prob:.4f}')
        ax.set_xlabel('Вероятность перехода P(j | i)', fontsize=12)
        ax.set_ylabel('Число рёбер', fontsize=12)
        ax.set_yscale('log')
        ax.set_title('Распределение вероятностей переходов\n'
                     '(логарифмическая шкала по оси Y)',
                     fontsize=13, fontweight='bold')
        ax.legend(fontsize=10, loc='upper right')
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    def __print_shape(self) -> None:
        shape = self.df.shape
        print(f'Датасет: {shape[0]} записей')

    def __print_hist_len_sessions(self) -> None:
        mean_len = self.df["session_length"].mean()
        median_len = self.df["session_length"].median()

        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(data=self.df["session_length"],
                     bins=self.max_session, binwidth=1,
                     color='#5B9BD5', edgecolor='black',
                     alpha=0.7, ax=ax,
                     label=f'Сессии (n={len(self.df)})')
        ax.axvline(mean_len, color='#E74C3C', linestyle='--',
                   linewidth=1.5,
                   label=f'Среднее = {mean_len:.1f}')
        ax.axvline(median_len, color='#2ECC71', linestyle='-.',
                   linewidth=1.5,
                   label=f'Медиана = {median_len:.1f}')
        ax.set_xlabel('Длина сессии (кол-во товаров)', fontsize=12)
        ax.set_ylabel('Число сессий', fontsize=12)
        ax.set_title('Распределение длин сессий', fontsize=13,
                     fontweight='bold')
        ax.set_xticks(np.arange(0, self.max_session + 1, 1))
        ax.legend(fontsize=10, loc='upper left')
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.show()

    def __print_log_log_goods(self) -> None:
        sorted_freqs = sorted(self.goods.values(), reverse=True)
        ranks = range(1, len(sorted_freqs) + 1)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # --- Левый: log-log ---
        axes[0].loglog(ranks, sorted_freqs, marker='.',
                       linestyle='none', alpha=0.6,
                       color='#5B9BD5',
                       label=f'Товары (n={len(sorted_freqs)})')
        axes[0].set_xlabel('Ранг товара', fontsize=12)
        axes[0].set_ylabel('Число просмотров', fontsize=12)
        axes[0].set_title('Распределение частот товаров (log-log)',
                          fontsize=13, fontweight='bold')
        axes[0].legend(fontsize=10, loc='upper right')
        axes[0].grid(True, which='both', alpha=0.3)

        # --- Правый: Парето ---
        cumulative = np.cumsum(sorted_freqs) / sum(sorted_freqs)
        axes[1].plot(ranks, cumulative, color='#5B9BD5',
                     linewidth=2, label='Кумулятивная доля')
        axes[1].axhline(0.8, color='#E74C3C', linestyle='--',
                        alpha=0.7, linewidth=1.5, label='80% просмотров')

        pareto_rank = np.searchsorted(cumulative, 0.8) + 1
        axes[1].axvline(pareto_rank, color='#E74C3C', linestyle=':',
                        alpha=0.5, linewidth=1)
        axes[1].annotate(f'{pareto_rank} товаров дают 80%\nпросмотров',
                         xy=(pareto_rank, 0.8),
                         xytext=(pareto_rank + 40, 0.65),
                         fontsize=9,
                         arrowprops=dict(arrowstyle='->', color='gray'),
                         bbox=dict(boxstyle='round,pad=0.3',
                                   facecolor='lightyellow',
                                   edgecolor='gray'))

        axes[1].set_xlabel('Ранг товара', fontsize=12)
        axes[1].set_ylabel('Кумулятивная доля просмотров', fontsize=12)
        axes[1].set_title('Парето-кривая (принцип 80/20)',
                          fontsize=13, fontweight='bold')
        axes[1].legend(fontsize=10, loc='lower right')
        axes[1].grid(alpha=0.3)

        fig.tight_layout()
        plt.show()

    def __print_log_log_sessions(self) -> None:
        out_degrees = [len(x) for x in self.transitions.values()]
        sorted_degrees = sorted(out_degrees, reverse=True)
        median_deg = np.median(sorted_degrees)

        print(f'\n  Out-degree вершин:')
        print(f'    Макс: {sorted_degrees[0]}')
        print(f'    Мин:  {sorted_degrees[-1]}')
        print(f'    Медиана: {median_deg:.0f}')

        ranks = range(1, len(sorted_degrees) + 1)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.loglog(ranks, sorted_degrees, marker='.',
                  linestyle='none', alpha=0.6,
                  color='#5B9BD5',
                  label=f'Товары-вершины (n={len(sorted_degrees)})')
        ax.axhline(median_deg, color='#2ECC71', linestyle='-.',
                   linewidth=1.5,
                   label=f'Медиана out-degree = {median_deg:.0f}')
        ax.set_xlabel('Ранг товара (по out-degree)', fontsize=12)
        ax.set_ylabel('Out-degree (число уникальных соседей)', fontsize=12)
        ax.set_title('Распределение out-degree вершин графа (log-log)',
                     fontsize=13, fontweight='bold')
        ax.legend(fontsize=10, loc='upper right')
        ax.grid(True, which='both', alpha=0.3)
        plt.tight_layout()
        plt.show()

    def __print_box_sessions(self) -> None:
        mean_len = self.df["session_length"].mean()

        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=self.df["session_length"], orient='h',
                    color='#5B9BD5', width=0.5, ax=ax)
        ax.axvline(mean_len, color='#E74C3C', linestyle='--',
                   linewidth=1.5,
                   label=f'Среднее = {mean_len:.1f}')
        ax.set_xlabel('Длина сессии (кол-во товаров)', fontsize=12)
        ax.set_ylabel('')
        ax.set_title('Боксплот длин сессий', fontsize=13,
                     fontweight='bold')
        ax.legend(fontsize=10, loc='upper right')
        ax.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.show()
