from collections import defaultdict
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


class Eda:
    def __init__(self, dataset: list, transitions: defaultdict) -> None:
        self.dataset = dataset
        self.transitions = transitions

    def __print_shape(self) -> None:
        shape = self.df.shape
        print(f'Датасет: {shape[0]} записей')

    def __print_session(self) -> None:
        max_session = self.df["session_length"].max()
        min_session = self.df["session_length"].min()
        self.max_session = max_session
        self.min_session = min_session
        mean_session = self.df["session_length"].mean()
        mode_session = self.df["session_length"].mode()[0]

        print(f'Максимальное кол-во кликов в сессии {max_session}\n\
Минимальное кол-во кликов в сессии {min_session}\n\
Среднее кол-во кликов в сессии {mean_session}\n\
Мода кол-ва кликов в сессии {mode_session}')

    def analyse(self) -> None:
        self.df = pd.DataFrame(self.dataset)
        self.df["session_length"] = self.df.notna().sum(axis=1)

        self.__print_shape()
        self.__print_session()
        self.__print_distibution_len_sessions()

    def __print_distibution_len_sessions(self) -> None:
        plt.figure(figsize=(8, 5))
        sns.histplot(data=self.df["session_length"],
                     bins=self.max_session, binwidth=1)
        plt.xticks(np.arange(0, 21, 1))
        plt.show()
