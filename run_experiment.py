#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Главный сценарий эксперимента НИР (3 семестр).

Реализует конвейер интеллектуального анализа данных и проводит сравнительный
эксперимент: базовые методы против ансамблевых на эталонном наборе данных
в единых условиях (повторная стратифицированная кросс-валидация).

Запуск:  python run_experiment.py
Результаты: results/metrics.csv, results/summary.json
"""
import json, platform, csv, os, sys, warnings
import numpy as np
import sklearn
from sklearn.datasets import load_breast_cancer, make_classification

from dmpipeline.preprocessing import build_preprocessor, encode_hi
from dmpipeline.feature_selection import build_selector
from dmpipeline.models import get_models, BASELINES, ENSEMBLES
from dmpipeline.evaluation import evaluate, summary, METRICS

SEED = 42
N_SPLITS, N_REPEATS = 5, 5
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
warnings.filterwarnings("ignore", category=FutureWarning)
os.makedirs(RESULTS, exist_ok=True)


def get_datasets():
    """Три набора данных разной природы.

    D1 — реальный, малый, почти линейно разделимый (Breast Cancer Wisconsin).
    D2 — модельный набор с контролируемой нелинейностью и шумом: 2000 объектов,
    30 признаков (8 информативных, 10 избыточных, остальные шумовые), по 3 кластера
    на класс, 8 % зашумлённых меток — условия, типичные для сложных прикладных данных.
    D3 — реальный крупный набор HI (22 272 объекта, 1993 г., США): прогноз наличия
    у жены медицинской страховки через работу; смешанные типы признаков
    (бинарные, порядковые, категориальные, числовые), дисбаланс классов 63/37.
    Файл: data/hi_1993.csv (пакет Ecdat; Olson, 1998).
    """
    import pandas as pd
    Xh, yh, _ = encode_hi(pd.read_csv(os.path.join(HERE, "data", "hi_1993.csv")))
    bc = load_breast_cancer()
    Xs, ys = make_classification(n_samples=2000, n_features=30, n_informative=8,
                                 n_redundant=10, n_repeated=0, n_clusters_per_class=3,
                                 flip_y=0.08, class_sep=0.8, random_state=SEED)
    return {
        "Breast Cancer Wisconsin (реальный, 569×30)": (bc.data, bc.target),
        "Модельный набор (нелинейный, шумный, 2000×30)": (Xs, ys),
        "HI — страхование (реальный, 22272×12)": (Xh, yh),
    }


def run_on_dataset(title, X, y, pre, models):
    print(f"\n=== Набор данных: {title} ===")
    print(f"{X.shape[0]} объектов, {X.shape[1]} признаков, 2 класса; "
          f"оценка: {N_SPLITS}×{N_REPEATS}-кратная стратифицированная кросс-валидация")
    header = f"{'Модель':36s} {'Accuracy':>9s} {'F1':>14s} {'ROC-AUC':>14s} {'t,с':>7s}"
    print(header); print("-" * len(header))
    sel = build_selector(k="all")
    rows, summ = [], {}
    for name, model in models.items():
        res = evaluate(model, X, y, pre, sel, N_SPLITS, N_REPEATS, SEED)
        s = {m: summary(res[m]) for m in METRICS}
        summ[name] = {m: s[m] for m in METRICS}; summ[name]["fit_time_s"] = res["_fit_time"]
        print(f"{name:36s} {s['accuracy']['mean']:9.4f} "
              f"{s['f1']['mean']:.4f}±{s['f1']['ci']:.4f} "
              f"{s['roc_auc']['mean']:.4f}±{s['roc_auc']['ci']:.4f} {res['_fit_time']:7.2f}")
        for i in range(len(res["f1"])):
            rows.append({"dataset": title, "model": name, **{m: res[m][i] for m in METRICS}})
    return rows, summ


def main():
    pre = build_preprocessor(scale=True)
    models = get_models(SEED)
    all_rows, all_summ = [], {}
    for title, (X, y) in get_datasets().items():
        rows, summ = run_on_dataset(title, X, y, pre, models)
        all_rows += rows; all_summ[title] = _to_jsonable(summ)

    with open(os.path.join(RESULTS, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "model", *METRICS]); w.writeheader(); w.writerows(all_rows)
    env = environment()
    json.dump({"env": env, "summary": all_summ},
              open(os.path.join(RESULTS, "summary.json"), "w"), ensure_ascii=False, indent=2)

    # эксперимент 2 — влияние отбора признаков на модельном наборе
    print("\n=== Эксперимент 2 — влияние отбора признаков (модельный набор) ===")
    Xs, ys = list(get_datasets().values())[1]
    fs = {}
    for name in ("Случайный лес", "Градиентный бустинг", "SVM (RBF)"):
        full = summary(evaluate(models[name], Xs, ys, pre, build_selector("all"),
                                N_SPLITS, N_REPEATS, SEED)["f1"])["mean"]
        red = summary(evaluate(models[name], Xs, ys, pre, build_selector(15),
                               N_SPLITS, N_REPEATS, SEED)["f1"])["mean"]
        fs[name] = {"all": full, "k15": red}
        print(f"  {name:22s} F1: все 30 = {full:.4f} | 15 информ. призн. = {red:.4f}")
    json.dump(fs, open(os.path.join(RESULTS, "feature_selection.json"), "w"),
              ensure_ascii=False, indent=2)
    print("\nГотово. Результаты сохранены в каталоге results/.")


def environment():
    """Версии ПО и характеристики оборудования (для паспорта эксперимента)."""
    import scipy
    cpu = platform.processor() or platform.machine()
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip(); break
    except OSError:
        pass
    ram = None
    try:
        for line in open("/proc/meminfo", encoding="utf-8"):
            if line.startswith("MemTotal"):
                ram = round(int(line.split()[1]) / 1024 / 1024, 1); break
    except OSError:
        pass
    return {"python": platform.python_version(), "sklearn": sklearn.__version__,
            "numpy": np.__version__, "scipy": scipy.__version__,
            "os": f"{platform.system()} {platform.release()}", "cpu": cpu,
            "cpu_count": os.cpu_count(), "ram_gb": ram,
            "seed": SEED, "n_splits": N_SPLITS, "n_repeats": N_REPEATS}


def _to_jsonable(d):
    return {k: {m: (vv if not isinstance(vv, dict) else {kk: float(x) for kk, x in vv.items()})
                for m, vv in v.items()} for k, v in d.items()}


if __name__ == "__main__":
    main()
