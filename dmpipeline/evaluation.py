"""Этап оценки качества (сущность «Оценка качества» логической модели).

Метрики: accuracy, precision, recall, F1, ROC-AUC (раздел 2.1 отчёта НИР).
Оценка выполняется многократной стратифицированной k-блочной кросс-валидацией;
по повторам считаются среднее, стандартное отклонение и доверительный интервал.
"""
import time
import numpy as np
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def _score(y_true, y_pred, y_proba):
    return {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1":        f1_score(y_true, y_pred, zero_division=0),
        "roc_auc":   roc_auc_score(y_true, y_proba) if y_proba is not None else np.nan,
    }


def evaluate(model, X, y, pre, sel, n_splits=5, n_repeats=5, base_seed=42):
    """Повторная стратифицированная кросс-валидация одной модели.

    Возвращает словарь: по каждой метрике список значений (n_repeats*n_splits),
    а также суммарное время обучения. Предобработка и отбор признаков
    настраиваются ТОЛЬКО на обучающих блоках, что исключает утечку данных.
    """
    out = {m: [] for m in METRICS}
    fit_time = 0.0
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=base_seed + r)
        for tr, te in skf.split(X, y):
            Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
            p = clone(pre); s = clone(sel); m = clone(model)
            Xtr2 = s.fit_transform(p.fit_transform(Xtr, ytr), ytr)
            Xte2 = s.transform(p.transform(Xte))
            t0 = time.perf_counter(); m.fit(Xtr2, ytr); fit_time += time.perf_counter() - t0
            y_pred = m.predict(Xte2)
            y_proba = m.predict_proba(Xte2)[:, 1] if hasattr(m, "predict_proba") else None
            sc = _score(yte, y_pred, y_proba)
            for k in METRICS:
                out[k].append(sc[k])
    out["_fit_time"] = fit_time
    return out


def summary(values, confidence=0.95):
    """Среднее, стандартное отклонение и полуширина доверительного интервала."""
    a = np.asarray(values, dtype=float)
    a = a[~np.isnan(a)]
    mean = a.mean(); sd = a.std(ddof=1)
    n = len(a)
    h = stats.t.ppf((1 + confidence) / 2, n - 1) * sd / np.sqrt(n)
    return {"mean": mean, "std": sd, "ci": h, "n": n}
