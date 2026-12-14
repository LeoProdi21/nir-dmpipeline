"""Автотесты прототипа dmpipeline (запуск: python -m pytest -q tests)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dmpipeline.preprocessing import build_preprocessor, encode_hi  # noqa: E402
from dmpipeline.feature_selection import build_selector  # noqa: E402
from dmpipeline.models import get_models, BASELINES, ENSEMBLES, MODERN  # noqa: E402
from dmpipeline.evaluation import evaluate, summary, METRICS  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "hi_1993.csv")


@pytest.fixture(scope="module")
def bc():
    d = load_breast_cancer()
    return d.data, d.target


def test_preprocessor_imputes_and_scales():
    X = np.array([[1.0, np.nan], [3.0, 4.0], [5.0, 8.0]])
    Z = build_preprocessor(scale=True).fit_transform(X)
    assert not np.isnan(Z).any()
    assert np.allclose(Z.mean(axis=0), 0.0)
    assert np.allclose(Z.std(axis=0), 1.0)


def test_selector_keeps_k_features(bc):
    X, y = bc
    assert build_selector(10).fit_transform(X, y).shape == (len(y), 10)
    assert build_selector("all").fit_transform(X, y).shape == X.shape


def test_models_registry():
    models = get_models(42)
    assert len(models) == 7
    for name in (*BASELINES, *ENSEMBLES, *MODERN):
        assert name in models


def test_summary_statistics():
    s = summary([1.0, 2.0, 3.0, 4.0, 5.0])
    assert s["mean"] == pytest.approx(3.0)
    assert s["std"] == pytest.approx(np.std([1, 2, 3, 4, 5], ddof=1))
    # t(0,975; 4) = 2,776
    assert s["ci"] == pytest.approx(2.776 * s["std"] / np.sqrt(5), rel=1e-3)
    assert s["n"] == 5


def test_evaluate_returns_all_metrics(bc):
    X, y = bc
    res = evaluate(get_models(42)["Логистическая регрессия (baseline)"], X, y,
                   build_preprocessor(), build_selector("all"), n_splits=3, n_repeats=2)
    for m in METRICS:
        assert len(res[m]) == 6
        assert all(0.0 <= v <= 1.0 for v in res[m])
    assert np.mean(res["roc_auc"]) > 0.95


def test_reproducibility_same_seed(bc):
    X, y = bc
    model = get_models(42)["Случайный лес"]
    a = evaluate(model, X, y, build_preprocessor(), build_selector("all"), 3, 1, 7)["f1"]
    b = evaluate(model, X, y, build_preprocessor(), build_selector("all"), 3, 1, 7)["f1"]
    assert a == b


def test_no_leakage_preprocessor_fitted_on_train_only():
    """Если бы масштабирование видело тестовый блок, константный сдвиг теста
    обнулялся бы; при корректной схеме он сохраняется."""
    rng = np.random.default_rng(0)
    Xtr, Xte = rng.normal(size=(100, 3)), rng.normal(size=(20, 3)) + 10
    p = build_preprocessor().fit(Xtr)
    assert p.transform(Xte).mean() > 5


@pytest.mark.skipif(not os.path.exists(DATA), reason="нет data/hi_1993.csv")
def test_encode_hi():
    X, y, cols = encode_hi(pd.read_csv(DATA))
    assert X.shape == (22272, 12)
    assert set(np.unique(y)) == {0, 1}
    assert not np.isnan(X).any()
    assert "race" not in cols and "wght" not in cols
    assert 0.35 < y.mean() < 0.40
