"""Rebuild all selected fits and check every result and prediction."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from run_experiment import (ROOT, GRID, COMPACT, MODES, load_data, task_data,
                            outer_splits, model_seed, create_model,
                            select_and_fit, summarize, rmse)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def close(a, b):
    np.testing.assert_allclose(float(a), float(b), rtol=2e-7, atol=2e-10)


def compare_tree(got, expected):
    if isinstance(expected, dict):
        assert got.keys() == expected.keys()
        for key in expected:
            compare_tree(got[key], expected[key])
    elif isinstance(expected, (float, int)):
        close(got, expected)
    else:
        assert got == expected


def verify(output, reselect=False):
    output = Path(output)
    summary = json.loads((output / "summary.json").read_text())
    grid = GRID if summary["grid"] == "full" else COMPACT
    assert summary["grid_size"] == len(grid)
    folds = read_csv(output / "folds.csv")
    predictions = read_csv(output / "predictions.csv")
    X_all, labels, ids = load_data()
    splits = outer_splits(labels)
    assert len(folds) == 60 and len(predictions) == 6 * len(ids)
    assert summary["prediction_rows"] == len(predictions)
    fold_keys = {(f["mode"], int(f["fold"]), int(f["repeat"])) for f in folds}
    assert fold_keys == {(m, f, r) for m in MODES for f in range(10) for r in range(3)}
    pred_groups = {}
    for p in predictions:
        key = (p["mode"], int(p["fold"]), int(p["repeat"]))
        pred_groups.setdefault(key, []).append(p)
    assert set(pred_groups) == fold_keys
    for fold in folds:
        mode, f, r = fold["mode"], int(fold["fold"]), int(fold["repeat"])
        X, y = task_data(X_all, labels, mode)
        tr, te = splits[f]
        assert len(tr) == int(fold["n_train"]) and len(te) == int(fold["n_test"])
        params = int(fold["D"]), float(fold["gamma"]), float(fold["delta"])
        assert params in grid
        seed = model_seed(f, r, 99)
        assert seed == int(fold["seed"])
        if reselect:
            model, chosen, loss, rejected, outer_rejected = select_and_fit(
                X[tr], y[tr], labels[tr], mode, f, r, grid)
            assert chosen == params
            close(loss, fold["inner_loss"])
            assert rejected == int(fold["inner_rejections"])
            assert outer_rejected == int(fold["outer_rejections"])
        else:
            model = create_model(mode, params, seed).fit(X[tr], y[tr])
        diag = model.diagnostics_
        assert diag.min_eigenvalue > diag.pd_tolerance
        assert diag.relative_residual <= 1e-10
        for key in ("min_eigenvalue", "max_eigenvalue", "pd_tolerance",
                    "condition_number", "relative_residual"):
            close(getattr(diag, key), fold[key])
        ps = pred_groups[(mode, f, r)]
        assert [int(p["row_id"]) for p in ps] == ids[te].tolist()
        pred = model.predict(X[te])
        np.testing.assert_allclose([float(p["actual"]) for p in ps], y[te])
        np.testing.assert_allclose([float(p["prediction"]) for p in ps], pred,
                                   rtol=1e-8, atol=1e-10)
        if mode == "classification":
            close(np.mean(pred == y[te]), fold["accuracy"])
            scores = model.decision_function(X[te])
            np.testing.assert_allclose([[float(p[f"score_{j}"]) for j in range(3)]
                                        for p in ps], scores, rtol=1e-8, atol=1e-10)
        else:
            actual = model.scale_target(y[te])
            scaled = model.predict_scaled(X[te])
            np.testing.assert_allclose([float(p["scaled_actual"]) for p in ps], actual)
            np.testing.assert_allclose([float(p["scaled_prediction"]) for p in ps], scaled,
                                       rtol=1e-8, atol=1e-10)
            close(model.target_min_, fold["target_min"])
            close(model.target_span_, fold["target_span"])
            close(rmse(actual, scaled), fold["rmse_scaled"])
            close(rmse(y[te], pred), fold["rmse_original"])
            close(rmse(actual, scaled) / np.sqrt(len(te)), fold["printed_eq4_scaled"])
    for mode in MODES:
        for repeat in range(3):
            selected = [int(p["row_id"]) for p in predictions if p["mode"] == mode
                        and int(p["repeat"]) == repeat]
            assert sorted(selected) == ids.tolist()
    numeric = []
    for row in folds:
        numeric.append({key: (value if key == "mode" or value == "" else float(value))
                        for key, value in row.items()})
    compare_tree(summarize(numeric), summary["results"])
    print(f"PASS: {len(folds)} fitted models and {len(predictions)} predictions.")
    print("PASS: outer partition coverage, spectra, residuals, metrics and summary.")
    if reselect:
        print("PASS: all 60 nested grid selections, including rejection counts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--reselect", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        verify(args.output, args.reselect)
