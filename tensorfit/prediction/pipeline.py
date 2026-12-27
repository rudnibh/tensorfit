"""Training, leak-free evaluation, baseline comparisons, ablation, and versioned serving."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tensorfit.config import get_settings
from tensorfit.persistence import PredictionEvaluation, PredictionModel, get_db_manager
from tensorfit.prediction.features import build_feature_matrix, extract_feature_row
from tensorfit.statistics import spearman_correlation


def _build_regressor(algorithm: str, seed: int) -> Any:
    if algorithm == "linear":
        return Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    if algorithm == "ridge":
        return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))])
    if algorithm == "random_forest":
        return RandomForestRegressor(
            n_estimators=200,
            max_depth=18,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        )
    if algorithm == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(
            max_iter=250,
            learning_rate=0.06,
            max_depth=8,
            random_state=seed,
        )
    if algorithm == "xgboost":
        try:
            import xgboost as xgb

            return xgb.XGBRegressor(
                n_estimators=250,
                learning_rate=0.06,
                max_depth=6,
                random_state=seed,
                n_jobs=-1,
            )
        except Exception as exc:
            raise ValueError(f"XGBoost requested but not installed: {exc}") from exc
    raise ValueError(f"Unsupported algorithm '{algorithm}'")


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | None]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.clip(np.asarray(y_pred, dtype=np.float64), 1e-6, None)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    ape = np.abs(y_pred - y_true) / np.clip(np.abs(y_true), 1e-6, None) * 100.0
    mdape = float(np.median(ape))
    r2 = float(r2_score(y_true, y_pred)) if y_true.size >= 2 and np.std(y_true) > 0 else None
    rho = spearman_correlation(y_true, y_pred)["rho"]
    return {
        "mae_ms": mae,
        "rmse_ms": rmse,
        "mdape_pct": mdape,
        "r2_score": r2,
        "spearman_rho": rho,
    }


def _fit_predict(
    algorithm: str,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_te: pd.DataFrame,
    *,
    log_target: bool,
    seed: int,
) -> tuple[Any, np.ndarray]:
    model = _build_regressor(algorithm, seed)
    target_tr = np.log1p(np.clip(y_tr, 0.0, None)) if log_target else y_tr
    model.fit(X_tr, target_tr)
    raw_pred = model.predict(X_te)
    pred_ms = np.expm1(raw_pred) if log_target else raw_pred
    pred_ms = np.clip(pred_ms, 1e-6, None)
    return model, pred_ms


def _extract_feature_importance(model: Any, feature_names: list[str]) -> dict[str, float]:
    est = model.named_steps["model"] if isinstance(model, Pipeline) else model
    importances: np.ndarray | None = None
    if hasattr(est, "feature_importances_"):
        importances = np.asarray(est.feature_importances_, dtype=np.float64)
    elif hasattr(est, "coef_"):
        importances = np.abs(np.asarray(est.coef_, dtype=np.float64).ravel())
    if importances is None or importances.size != len(feature_names):
        return {}
    total = float(importances.sum())
    if total > 0:
        importances = importances / total
    pairs = sorted(zip(feature_names, importances.tolist(), strict=False), key=lambda kv: kv[1], reverse=True)
    return {k: round(float(v), 6) for k, v in pairs[:25]}


def _baseline_comparisons(
    records_tr: list[dict[str, Any]],
    records_te: list[dict[str, Any]],
    y_tr: np.ndarray,
    y_te: np.ndarray,
) -> dict[str, Any]:
    X_tr_all, _ = build_feature_matrix(records_tr)
    X_te_all, _ = build_feature_matrix(records_te)
    out: dict[str, Any] = {}

    for bname, col in (
        ("params_regression", "log_params"),
        ("flops_regression", "log_flops"),
        ("model_size_regression", "log_activation_bytes"),
    ):
        reg = LinearRegression()
        reg.fit(X_tr_all[[col]], np.log1p(np.clip(y_tr, 0.0, None)))
        pred = np.clip(np.expm1(reg.predict(X_te_all[[col]])), 1e-6, None)
        out[bname] = _compute_metrics(y_te, pred)

    # Analytical roofline-inspired linear scaling baseline (flops / fitted peak throughput + launch overhead)
    flops_tr = X_tr_all["flops_estimate"].to_numpy(dtype=np.float64).reshape(-1, 1)
    flops_te = X_te_all["flops_estimate"].to_numpy(dtype=np.float64).reshape(-1, 1)
    roof = LinearRegression()
    roof.fit(flops_tr, y_tr)
    out["analytical_flop_linear"] = _compute_metrics(y_te, np.clip(roof.predict(flops_te), 1e-6, None))
    return out


def _make_split(
    records: list[dict[str, Any]],
    strategy: str,
    seed: int,
    test_size: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, str]:
    n = len(records)
    idx_all = np.arange(n)

    if strategy == "unseen_dimensions":
        # Group strictly by (n, k) shape pair so no tensor dimension pair leaks
        groups = np.array([f"{r.get('n')}_{r.get('k')}" for r in records])
        unique_groups = np.unique(groups)
        if unique_groups.size >= 4:
            gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
            tr, te = next(gss.split(idx_all, groups=groups))
            return tr, te, "Grouped by (N, K) dimension pair — tests generalization to unseen tensor dimensions."
        return _make_split(records, "grouped_random", seed, test_size)

    if strategy in {"unseen_architecture", "unseen_family"}:
        groups = np.array([str(r.get("operation") or r.get("family") or "linear") for r in records])
        unique_groups = np.unique(groups)
        if unique_groups.size >= 2:
            # Hold out one operator/family cleanly
            rng = np.random.default_rng(seed)
            held_out = str(rng.choice(unique_groups))
            te = idx_all[groups == held_out]
            tr = idx_all[groups != held_out]
            if tr.size >= 5 and te.size >= 2:
                return tr, te, f"Held-out operator/family '{held_out}' — zero family overlap between train and test."
        return tr_fallback(idx_all, records, seed, test_size)

    if strategy == "cross_hardware":
        devices = np.array([str(r.get("device") or "cpu") for r in records])
        unique_devs = np.unique(devices)
        if unique_devs.size >= 2:
            tr = idx_all[devices == unique_devs[0]]
            te = idx_all[devices == unique_devs[1]]
            return tr, te, f"Cross-device split: train on {unique_devs[0]}, test on {unique_devs[1]}."
        return (
            np.array([], dtype=int),
            np.array([], dtype=int),
            f"Only one device ({unique_devs[0]}) present in dataset; cross-hardware generalization cannot be claimed.",
        )

    # Default: grouped by config_hash to prevent repeated timing samples leaking
    return tr_fallback(idx_all, records, seed, test_size)


def tr_fallback(idx_all: np.ndarray, records: list[dict[str, Any]], seed: int, test_size: float) -> tuple[np.ndarray, np.ndarray, str]:
    groups = np.array([
        str(r.get("config_hash") or f"{r.get('operation')}_{r.get('device')}_{r.get('precision')}_{r.get('batch_size')}_{r.get('m')}_{r.get('n')}_{r.get('k')}_{r.get('contiguous', True)}")
        for r in records
    ])
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(gss.split(idx_all, groups=groups))
    return tr, te, "Grouped by configuration hash — prevents repeated timing samples from leaking across train/test."


def run_feature_ablation(
    records: list[dict[str, Any]],
    *,
    algorithm: str = "hist_gradient_boosting",
    log_target: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Experiment H: quantify predictor impact when removing each feature group."""
    y = np.array([float(r["median_ms"]) for r in records], dtype=np.float64)
    tr, te, note = _make_split(records, "grouped_random", seed)
    if tr.size < 5 or te.size < 2:
        return {"error": "Insufficient rows for ablation", "note": note}

    results: dict[str, Any] = {}
    for label, drop in (
        ("full_model", []),
        ("without_alignment", ["alignment"]),
        ("without_hardware", ["hardware"]),
        ("without_layout", ["layout"]),
        ("without_flops_params", ["complexity"]),
        ("without_precision", ["precision"]),
    ):
        X, cols = build_feature_matrix(records, exclude_groups=drop)
        _, pred = _fit_predict(algorithm, X.iloc[tr], y[tr], X.iloc[te], log_target=log_target, seed=seed)
        metrics = _compute_metrics(y[te], pred)
        results[label] = {**metrics, "num_features": len(cols), "dropped_groups": drop}

    full_mae = results["full_model"]["mae_ms"]
    for _label, val in results.items():
        val["delta_mae_vs_full_ms"] = (
            float(val["mae_ms"] - full_mae) if (val["mae_ms"] is not None and full_mae is not None) else None
        )
    return {"algorithm": algorithm, "split_note": note, "ablations": results}


def train_and_evaluate_predictor(
    records: list[dict[str, Any]],
    *,
    algorithm: str = "hist_gradient_boosting",
    name: str | None = None,
    log_target: bool = True,
    split_strategies: list[str] | None = None,
    run_ablation: bool = True,
    persist_to_db: bool = True,
    database_url: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Train predictor, evaluate across leak-free splits, compare baselines, and persist artifacts."""
    valid = [
        r for r in records
        if r.get("median_ms") is not None and float(r["median_ms"]) > 0 and r.get("status") in (None, "completed", "ok")
    ]
    if len(valid) < 12:
        raise ValueError(
            f"Need at least 12 completed benchmark configurations to train a predictor (got {len(valid)})."
        )

    strategies = split_strategies or ["grouped_random", "unseen_dimensions", "unseen_family", "cross_hardware"]
    y = np.array([float(r["median_ms"]) for r in valid], dtype=np.float64)
    X_full, feature_cols = build_feature_matrix(valid)
    devices = sorted({str(r.get("device") or "cpu") for r in valid})

    evaluations: dict[str, Any] = {}
    for strat in strategies:
        tr, te, note = _make_split(valid, strat, seed)
        if tr.size == 0 or te.size == 0:
            evaluations[strat] = {"status": "unavailable", "notes": note}
            continue
        model_s, pred_s = _fit_predict(
            algorithm, X_full.iloc[tr], y[tr], X_full.iloc[te], log_target=log_target, seed=seed
        )
        metrics = _compute_metrics(y[te], pred_s)
        baselines = _baseline_comparisons(
            [valid[i] for i in tr], [valid[i] for i in te], y[tr], y[te]
        )
        residuals = (pred_s - y[te]).tolist()
        scatter = [
            {
                "actual_ms": float(a),
                "predicted_ms": float(p),
                "residual_ms": float(p - a),
                "operation": str(valid[idx].get("operation") or "linear"),
                "device": str(valid[idx].get("device") or "cpu"),
                "dim": int(valid[idx].get("n") or 0),
                "batch_size": int(valid[idx].get("batch_size") or 1),
            }
            for idx, a, p in zip(te.tolist(), y[te].tolist(), pred_s.tolist(), strict=False)
        ]
        evaluations[strat] = {
            "status": "completed",
            "train_rows": int(tr.size),
            "test_rows": int(te.size),
            "notes": note,
            "metrics": metrics,
            "feature_importance": _extract_feature_importance(model_s, feature_cols),
            "baseline_comparison": baselines,
            "residuals_json": {
                "points": scatter[:300],
                "residual_quantiles": {
                    "q05": float(np.percentile(residuals, 5)),
                    "q25": float(np.percentile(residuals, 25)),
                    "q50": float(np.percentile(residuals, 50)),
                    "q75": float(np.percentile(residuals, 75)),
                    "q95": float(np.percentile(residuals, 95)),
                },
            },
        }

    ablation_res = (
        run_feature_ablation(valid, algorithm=algorithm, log_target=log_target, seed=seed)
        if run_ablation
        else {}
    )

    # Fit final serving artifact on all valid rows
    final_model = _build_regressor(algorithm, seed)
    final_target = np.log1p(np.clip(y, 0.0, None)) if log_target else y
    final_model.fit(X_full, final_target)

    settings = get_settings()
    ts = int(time.time())
    model_label = name or f"{algorithm}_{ts}"
    artifact_path = settings.artifacts_dir / f"predictor_{model_label}.joblib"
    schema_path = settings.artifacts_dir / f"predictor_{model_label}_schema.json"
    joblib.dump({"model": final_model, "log_target": log_target, "feature_columns": feature_cols, "algorithm": algorithm, "device_scope": devices}, artifact_path)
    schema_payload = {
        "name": model_label,
        "algorithm": algorithm,
        "log_target": log_target,
        "feature_columns": feature_cols,
        "training_rows": len(valid),
        "device_scope": devices,
        "created_at_epoch": ts,
        "single_device_warning": len(devices) < 2,
    }
    schema_path.write_text(json.dumps(schema_payload, indent=2), encoding="utf-8")

    db_model_id: int | None = None
    if persist_to_db:
        db = get_db_manager(database_url)
        with db.session() as sess:
            pm = PredictionModel(
                name=model_label,
                version="1.0.0",
                algorithm=algorithm,
                log_target=log_target,
                feature_columns=feature_cols,
                training_rows=len(valid),
                device_scope=devices,
                artifact_path=str(artifact_path),
                schema_path=str(schema_path),
                hyperparams_json={"seed": seed, "log_target": log_target},
                status="ready",
            )
            sess.add(pm)
            sess.flush()
            db_model_id = pm.id
            for strat, ev in evaluations.items():
                if ev.get("status") != "completed":
                    sess.add(
                        PredictionEvaluation(
                            model_id=pm.id,
                            split_strategy=strat,
                            notes=ev.get("notes"),
                            ablation_json=ablation_res if strat == "grouped_random" else {},
                        )
                    )
                    continue
                m = ev["metrics"]
                sess.add(
                    PredictionEvaluation(
                        model_id=pm.id,
                        split_strategy=strat,
                        mae_ms=m["mae_ms"],
                        rmse_ms=m["rmse_ms"],
                        mdape_pct=m["mdape_pct"],
                        r2_score=m["r2_score"],
                        spearman_rho=m["spearman_rho"],
                        feature_importance=ev["feature_importance"],
                        baseline_comparison=ev["baseline_comparison"],
                        residuals_json=ev["residuals_json"],
                        ablation_json=ablation_res if strat == "grouped_random" else {},
                        notes=ev.get("notes"),
                    )
                )

    return {
        "model_id": db_model_id,
        "name": model_label,
        "algorithm": algorithm,
        "log_target": log_target,
        "training_rows": len(valid),
        "device_scope": devices,
        "artifact_path": str(artifact_path),
        "schema_path": str(schema_path),
        "evaluations": evaluations,
        "ablation": ablation_res,
        "single_device_warning": len(devices) < 2,
    }


def load_prediction_artifact(artifact_path: str | Path) -> dict[str, Any]:
    return joblib.load(str(artifact_path))


def predict_latency(
    artifact: dict[str, Any],
    features_input: dict[str, Any],
) -> dict[str, Any]:
    row = extract_feature_row(features_input)
    cols = artifact["feature_columns"]
    X = pd.DataFrame([[row.get(c, 0.0) for c in cols]], columns=cols)
    model = artifact["model"]
    raw_pred = float(model.predict(X)[0])
    pred_ms = float(np.expm1(raw_pred)) if artifact.get("log_target", True) else raw_pred
    pred_ms = max(1e-6, pred_ms)

    # Random forest tree spread provides genuine ensemble uncertainty when available
    uncertainty_ms: float | None = None
    if hasattr(model, "estimators_"):
        tree_preds = [float(t.predict(X.to_numpy())[0]) for t in model.estimators_]
        if artifact.get("log_target", True):
            tree_preds = [float(np.expm1(p)) for p in tree_preds]
        uncertainty_ms = float(np.std(tree_preds))

    return {
        "predicted_latency_ms": pred_ms,
        "uncertainty_ms": uncertainty_ms,
        "algorithm": artifact.get("algorithm"),
        "device_scope": artifact.get("device_scope", []),
        "out_of_scope_device": str(features_input.get("device", "cpu")) not in artifact.get("device_scope", []),
    }
