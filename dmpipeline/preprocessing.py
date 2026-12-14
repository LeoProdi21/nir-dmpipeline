"""Этап предобработки данных: очистка, масштабирование, кодирование.

Соответствует этапу «подготовка данных» методологии CRISP-DM и сущности
«Набор данных» логической модели (отчёт НИР, раздел 2.3).
"""
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def build_preprocessor(scale: bool = True) -> Pipeline:
    """Возвращает конвейер предобработки числовых признаков.

    Шаги: заполнение пропусков медианой -> стандартизация (нулевое среднее,
    единичная дисперсия). Масштабирование критично для kNN и SVM.
    """
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)


EDUCATION_LEVELS = ["<9years", "9-11years", "12years", "13-15years", "16years", ">16years"]


def encode_hi(df):
    """Кодирование набора HI (Health Insurance and Hours Worked by Wives, 1993).

    Целевая переменная whi — есть ли у жены медицинская страховка через работу.
    Бинарные признаки yes/no -> 0/1; образование — порядковая шкала 0..5;
    регион — one-hot. Весовой коэффициент выборки (wght) и демографические
    признаки race/hispanic исключаются: первый не описывает объект, вторые
    исключены из соображений корректности (непредвзятости) модели.
    Кодирование не использует статистики по данным, поэтому не создаёт утечки.
    """
    import pandas as pd
    y = (df["whi"] == "yes").astype(int).to_numpy()
    X = df.drop(columns=["whi", "wght", "race", "hispanic"]).copy()
    for c in ("hhi", "hhi2"):
        X[c] = (X[c] == "yes").astype(int)
    X["education"] = X["education"].map({e: i for i, e in enumerate(EDUCATION_LEVELS)})
    X = pd.get_dummies(X, columns=["region"], dtype=float)
    return X.to_numpy(dtype=float), y, list(X.columns)
