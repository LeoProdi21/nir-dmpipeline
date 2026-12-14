"""Семейства алгоритмов классификации (сущность «Модель» логической модели).

Включает базовые методы (baseline) и ансамблевые методы на деревьях, выбор
которых обоснован в разделе 2.1 отчёта НИР.
"""
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier)


def get_models(seed: int = 42) -> dict:
    """Возвращает словарь {название: классификатор}.

    Базовые методы (baseline): логистическая регрессия, дерево решений.
    Прочие одиночные методы: kNN, SVM.
    Ансамблевые методы на деревьях: случайный лес, градиентный бустинг.
    Современный метод сравнения: гистограммный градиентный бустинг (подход LightGBM).
    """
    return {
        "Логистическая регрессия (baseline)": LogisticRegression(max_iter=1000, random_state=seed),
        "Дерево решений (baseline)":          DecisionTreeClassifier(random_state=seed),
        "kNN":                                 KNeighborsClassifier(n_neighbors=5),
        "SVM (RBF)":                           SVC(kernel="rbf", probability=True, random_state=seed),
        "Случайный лес":                       RandomForestClassifier(n_estimators=200, random_state=seed),
        "Градиентный бустинг":                 GradientBoostingClassifier(random_state=seed),
        # современный метод сравнения: гистограммный бустинг (подход LightGBM)
        "Гистограммный бустинг":               HistGradientBoostingClassifier(random_state=seed),
    }


# Какие модели считаются базовыми (для сравнения с ними ансамблей)
BASELINES = ("Логистическая регрессия (baseline)", "Дерево решений (baseline)")
ENSEMBLES = ("Случайный лес", "Градиентный бустинг", "Гистограммный бустинг")
MODERN = ("Гистограммный бустинг",)
