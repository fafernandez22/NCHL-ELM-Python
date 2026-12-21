"""Reproducible, nested cross-validation of the proposed NCHL-ELM only."""
import argparse
import csv
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
import sklearn
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from generate_data import FEATURES
from nchl_elm import NCHLELMClassifier, NCHLELMRegressor, NonConvexSystemError

ROOT = Path(__file__).resolve().parent
SPLIT_SEED = 2021
GRID = tuple(product((10, 20, 30, 40, 50),
                     (1e-7, 1e-2, 1e-1, 1., 1e5),
                     (1e-7, 1e-2, 1e3)))
COMPACT = tuple(product((10, 20), (1e-2, 1e-1), (1e-7, 1e-2)))
MODES = ("classification", "regression")


def load_data():
    rows = np.genfromtxt(ROOT / "data" / "wine.csv", delimiter=",",
                         names=True, dtype=float)
    ids = rows["row_id"].astype(int)
    X = np.column_stack([rows[f] for f in FEATURES])
    labels = rows["cultivar"].astype(int)
    assert np.array_equal(ids, np.arange(len(ids)))
    return X, labels, ids


def task_data(X, labels, mode):
    if mode == "classification":
        return X, labels
    if mode == "regression":
        # Alcohol is the target, never a regression predictor.
        return X[:, 1:], X[:, 0]
    raise ValueError(f"unknown mode {mode}")


def outer_splits(labels):
    return list(StratifiedKFold(n_splits=10, shuffle=True,
                               random_state=SPLIT_SEED).split(labels, labels))


def inner_splits(labels, fold):
    return list(StratifiedKFold(n_splits=5, shuffle=True,
                               random_state=SPLIT_SEED + fold + 1).split(labels, labels))


def model_seed(fold, repeat, inner):
    return 100000 + 1000 * fold + 100 * repeat + inner


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def create_model(mode, params, seed):
    model = NCHLELMClassifier if mode == "classification" else NCHLELMRegressor
    return model(D=params[0], gamma=params[1], delta=params[2],
                 random_state=seed)


def validation_loss(model, X, y, mode):
    if mode == "classification":
        return float(np.mean(model.predict(X) != y))
    return rmse(model.predict_scaled(X), model.scale_target(y))


def rank_grid(X, y, strata, mode, fold, repeat, grid):
    """Rank by inner mean loss, using deterministic grid order to break ties."""
    splits = inner_splits(strata, fold)
    feasible = []
    rejected = 0
    for i, params in enumerate(grid):
        losses = []
        for j, (tr, va) in enumerate(splits):
            try:
                model = create_model(mode, params, model_seed(fold, repeat, j))
                model.fit(X[tr], y[tr])
            except NonConvexSystemError:
                rejected += 1
                break
            losses.append(validation_loss(model, X[va], y[va], mode))
        if len(losses) == len(splits):
            feasible.append((float(np.mean(losses)), i, params))
    feasible.sort(key=lambda item: (item[0], item[1]))
    return feasible, rejected


def select_and_fit(X, y, strata, mode, fold, repeat, grid):
    ranked, rejected = rank_grid(X, y, strata, mode, fold, repeat, grid)
    seed = model_seed(fold, repeat, 99)
    outer_rejections = 0
    for loss, _, params in ranked:
        try:
            model = create_model(mode, params, seed).fit(X, y)
        except NonConvexSystemError:
            outer_rejections += 1
            continue
        return model, params, loss, rejected, outer_rejections
    raise RuntimeError("no numerically certified configuration on outer train")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(folds):
    result = {}
    for mode in MODES:
        items = [row for row in folds if row["mode"] == mode]
        metrics = ("accuracy",) if mode == "classification" else (
            "rmse_scaled", "rmse_original", "printed_eq4_scaled")
        result[mode] = {"outer_fits": len(items)}
        for name in metrics:
            values = np.array([row[name] for row in items], dtype=float)
            result[mode][name] = {
                "mean": float(values.mean()), "std": float(values.std(ddof=1))}
        result[mode]["inner_rejections"] = sum(row["inner_rejections"] for row in items)
        result[mode]["outer_rejections"] = sum(row["outer_rejections"] for row in items)
        result[mode]["min_eigenvalue"] = min(row["min_eigenvalue"] for row in items)
        result[mode]["max_relative_residual"] = max(row["relative_residual"] for row in items)
    return result


def run(output, grid_name="full"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    grid = GRID if grid_name == "full" else COMPACT
    X_all, labels, ids = load_data()
    folds, predictions = [], []
    start = time.perf_counter()
    for mode in MODES:
        X, y = task_data(X_all, labels, mode)
        for fold, (tr, te) in enumerate(outer_splits(labels)):
            for repeat in range(3):
                model, params, inner_loss, rejected, outer_rejections = select_and_fit(
                    X[tr], y[tr], labels[tr], mode, fold, repeat, grid)
                pred = model.predict(X[te])
                scaled_y = scaled_pred = scores = None
                if mode == "classification":
                    accuracy = float(np.mean(pred == y[te]))
                    scores = model.decision_function(X[te])
                    reg_scaled = reg_orig = printed = ""
                    target_min = target_span = ""
                else:
                    accuracy = ""
                    scaled_y = model.scale_target(y[te])
                    scaled_pred = model.predict_scaled(X[te])
                    target_min, target_span = model.target_min_, model.target_span_
                    reg_scaled = rmse(scaled_y, scaled_pred)
                    reg_orig = rmse(y[te], pred)
                    printed = reg_scaled / np.sqrt(len(te))
                D, gamma, delta = params
                folds.append({
                    "mode": mode, "fold": fold, "repeat": repeat,
                    "n_train": len(tr), "n_test": len(te),
                    "seed": model_seed(fold, repeat, 99),
                    "D": D, "gamma": gamma, "delta": delta,
                    "inner_loss": inner_loss, "inner_rejections": rejected,
                    "outer_rejections": outer_rejections,
                    "accuracy": accuracy, "rmse_scaled": reg_scaled,
                    "rmse_original": reg_orig, "printed_eq4_scaled": printed,
                    "target_min": target_min, "target_span": target_span,
                    **asdict(model.diagnostics_),
                })
                for i, index in enumerate(te):
                    predictions.append({
                        "mode": mode, "fold": fold, "repeat": repeat,
                        "row_id": int(ids[index]), "actual": y[index],
                        "prediction": pred[i],
                        "scaled_actual": "" if scaled_y is None else scaled_y[i],
                        "scaled_prediction": "" if scaled_pred is None else scaled_pred[i],
                        **{f"score_{j}": "" if scores is None else scores[i, j]
                           for j in range(3)},
                    })
                metric = accuracy if mode == "classification" else reg_scaled
                print(f"{mode:14s} fold={fold:02d} repeat={repeat} "
                      f"D={D:2d} gamma={gamma:g} delta={delta:g} "
                      f"metric={metric:.6f} rejected={rejected}/{len(grid)}", flush=True)
    write_csv(output / "folds.csv", folds)
    write_csv(output / "predictions.csv", predictions)
    summary = {
        "dataset": "UCI Wine (178 rows)", "grid": grid_name,
        "grid_size": len(grid), "outer_folds": 10, "repeats_per_fold": 3,
        "inner_folds": 5, "split_seed": SPLIT_SEED,
        "prediction_rows": len(predictions),
        "results": summarize(folds),
        "software": {"python": platform.python_version(),
                     "numpy": np.__version__, "scipy": scipy.__version__,
                     "scikit_learn": sklearn.__version__},
        "seconds": time.perf_counter() - start,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                         encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", choices=("full", "compact"), default="full")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.output, args.grid)


if __name__ == "__main__":
    main()
