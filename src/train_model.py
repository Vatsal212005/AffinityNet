# src/train_model.py
# Usage (from repo/src):
#   python train_model.py --data_dir ../data/processed --out_dir ../models --algo xgb --use_gpu
#
# Notes
# - Loads train/val/test splits if they exist; otherwise splits fingerprints.npy/targets.npy.
# - Supports: XGBoost (default), RandomForest, Ridge.
# - Saves: model.pkl, metrics.json, preds_{split}.npy, preds_test.csv
# - Targets are pX (e.g., pKi). To convert a prediction to nM: nM = 10**(9 - pX).

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib


def log(msg: str):
    print(f"[train] {msg}", flush=True)


def _fmt_bytes(nbytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    x = float(nbytes)
    while x >= 1024 and i < len(units) - 1:
        x /= 1024.0
        i += 1
    return f"{x:.2f} {units[i]}"


def _arr_info(name: str, arr: np.ndarray):
    if arr is None:
        log(f"{name}: <None>")
        return
    log(f"{name}: shape={arr.shape}, dtype={arr.dtype}, size={_fmt_bytes(arr.nbytes)}")


def _y_summary(name: str, y: np.ndarray):
    log(f"{name}: min={float(np.min(y)):.4f}, max={float(np.max(y)):.4f}, "
        f"mean={float(np.mean(y)):.4f}, std={float(np.std(y)):.4f}")


def _bin_hist(y: np.ndarray, label: str):
    bins = np.clip(((y - y.min()) / (y.max() - y.min() + 1e-8) * 10).astype(int), 0, 10)
    counts = np.bincount(bins, minlength=11)
    hist_str = ", ".join(f"{i}:{int(c)}" for i, c in enumerate(counts))
    log(f"{label} pX-bin histogram (0..10): [{hist_str}]")
    return bins, counts


def _safe_stratified_splits(
    X: np.ndarray, y: np.ndarray, seed: int
) -> Tuple[np.ndarray, ...]:
    """
    Make stratified splits by coarse pX bins when possible; otherwise fall back to random.
    Returns X_train, X_val, X_test, y_train, y_val, y_test
    """
    log("Preparing stratified splits (coarse pX bins 0..10)...")
    _arr_info("X (full)", X)
    _arr_info("y (full)", y)
    _y_summary("y (full)", y)
    bins, counts = _bin_hist(y, "FULL")

    need_random_1 = (counts < 2).any()
    if need_random_1:
        log("⚠️  Some FULL bins have <2 samples — using RANDOM split for train/holdout.")
    else:
        log("✅ FULL bins ok for stratification.")

    X_train, X_tmp, y_train, y_tmp, idx_train, idx_tmp = train_test_split(
        X, y, np.arange(len(y)), test_size=0.2, random_state=seed, stratify=None if need_random_1 else bins
    )
    log(f"Split-1 → Train: {X_train.shape[0]} rows, Holdout: {X_tmp.shape[0]} rows")

    _y_summary("y_train", y_train)
    _y_summary("y_holdout", y_tmp)
    _bin_hist(y_train, "TRAIN")
    _bin_hist(y_tmp,   "HOLDOUT")

    bins_tmp, counts_tmp = _bin_hist(y_tmp, "HOLDOUT (again)")
    need_random_2 = (counts_tmp < 2).any()
    if need_random_2:
        log("⚠️  Some HOLDOUT bins have <2 samples — using RANDOM split for val/test.")
    else:
        log("✅ HOLDOUT bins ok for stratification.")

    X_val, X_test, y_val, y_test, idx_val, idx_test = train_test_split(
        X_tmp, y_tmp, idx_tmp, test_size=0.5, random_state=seed, stratify=None if need_random_2 else bins_tmp
    )
    log(f"Split-2 → Val: {X_val.shape[0]} rows, Test: {X_test.shape[0]} rows")

    _y_summary("y_val", y_val)
    _y_summary("y_test", y_test)
    _bin_hist(y_val,  "VAL")
    _bin_hist(y_test, "TEST")

    return X_train, X_val, X_test, y_train, y_val, y_test


def load_splits_or_full(data_dir: Path, seed: int = 42):
    """Load X/y. Prefer pre-made splits; else split from full (safely)."""
    log(f"Checking for precomputed splits in: {data_dir}")
    X_train_p = data_dir / "X_train.npy"
    y_train_p = data_dir / "y_train.npy"
    X_val_p   = data_dir / "X_val.npy"
    y_val_p   = data_dir / "y_val.npy"
    X_test_p  = data_dir / "X_test.npy"
    y_test_p  = data_dir / "y_test.npy"

    for p in [X_train_p, y_train_p, X_val_p, y_val_p, X_test_p, y_test_p]:
        log(f" - {p.name}: {'FOUND' if p.exists() else 'missing'}")

    if all(p.exists() for p in [X_train_p, y_train_p, X_val_p, y_val_p, X_test_p, y_test_p]):
        log("✅ Found precomputed splits. Loading train/val/test...")
        X_train = np.load(X_train_p); _arr_info("X_train", X_train)
        y_train = np.load(y_train_p); _arr_info("y_train", y_train); _y_summary("y_train", y_train)
        X_val   = np.load(X_val_p);   _arr_info("X_val",   X_val)
        y_val   = np.load(y_val_p);   _arr_info("y_val",   y_val);   _y_summary("y_val",   y_val)
        X_test  = np.load(X_test_p);  _arr_info("X_test",  X_test)
        y_test  = np.load(y_test_p);  _arr_info("y_test",  y_test);  _y_summary("y_test",  y_test)
        return X_train, y_train, X_val, y_val, X_test, y_test

    # Else build from full
    fp = data_dir / "fingerprints.npy"
    tp = data_dir / "targets.npy"
    log("No splits found. Will create from full dataset:")
    log(f" - fingerprints: {fp} ({'FOUND' if fp.exists() else 'missing'})")
    log(f" - targets     : {tp} ({'FOUND' if tp.exists() else 'missing'})")
    X = np.load(fp); _arr_info("X (loaded)", X)
    y = np.load(tp); _arr_info("y (loaded)", y)
    log(f"Creating splits from full dataset: X={X.shape}, y={y.shape}")

    X_train, X_val, X_test, y_train, y_val, y_test = _safe_stratified_splits(X, y, seed)
    return X_train, y_train, X_val, y_val, X_test, y_test


def _maybe_to_float32_for(algo: str, *arrays):
    """
    Cast arrays to float32 for algos that expect/benefit from float features (xgb, ridge).
    Leave dtype unchanged for RF to save memory.
    """
    need_float = algo.lower() in ("xgb", "xgboost", "ridge", "linear", "lr")
    log(f"Dtype casting: algo='{algo}' → need_float32={need_float}")
    if not need_float:
        for i, a in enumerate(arrays):
            _arr_info(f"X[{i}] (no-cast)", a)
        return arrays
    casted = []
    for i, a in enumerate(arrays):
        if a is None:
            casted.append(None)
            log(f"X[{i}] is None (skipped cast)")
        elif not np.issubdtype(a.dtype, np.floating) or a.dtype != np.float32:
            log(f"X[{i}] casting {a.dtype} → float32")
            casted.append(a.astype(np.float32, copy=False))
            _arr_info(f"X[{i}] (casted)", casted[-1])
        else:
            log(f"X[{i}] already float32 (no cast)")
            casted.append(a)
            _arr_info(f"X[{i}] (kept)", a)
    return tuple(casted)


def build_model(algo: str, use_gpu: bool, seed: int):
    algo_lower = algo.lower()
    log(f"Building model: algo='{algo_lower}', use_gpu={use_gpu}, seed={seed}")
    if algo_lower in ["xgb", "xgboost"]:
        try:
            import xgboost as xgb
            from xgboost import XGBRegressor
            log(f"XGBoost version: {xgb.__version__}")
        except Exception as e:
            log("❌ XGBoost not installed. Try: pip install xgboost")
            raise

        # Try to use GPU if requested, otherwise fast CPU ('hist')
        tree_method = "gpu_hist" if use_gpu else "hist"
        log(f"XGB tree_method = '{tree_method}' (gpu={use_gpu})")
        model = XGBRegressor(
            n_estimators=1200,
            learning_rate=0.06,
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.6,
            reg_lambda=1.0,
            random_state=seed,
            objective="reg:squarederror",
            tree_method=tree_method,
            n_jobs=0,    # let xgb manage threads
            eval_metric="rmse",
            verbosity=1,
        )
        log(f"XGB params: {model.get_params()}")
        return model

    if algo_lower in ["rf", "randomforest", "random_forest"]:
        model = RandomForestRegressor(
            n_estimators=800,
            max_depth=None,
            min_samples_leaf=1,
            n_jobs=-1,
            random_state=seed,
            oob_score=False,
        )
        log(f"RF params: {model.get_params()}")
        return model

    if algo_lower in ["ridge", "linear", "lr"]:
        # Linear baseline; scale bits to mean=0, std=1
        model = Pipeline([
            ("scaler", StandardScaler(with_mean=False)),
            ("ridge", Ridge(alpha=3.0, random_state=seed))
        ])
        log(f"RIDGE pipeline: {model.get_params()}")
        return model

    raise ValueError(f"Unknown algo: {algo}. Use one of: xgb, rf, ridge")


def evaluate(y_true, y_pred):
    log("Computing metrics: RMSE, MAE, R2, Spearman...")
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mse)    
    r2  = r2_score(y_true, y_pred)
    # Spearman (robust ranking metric)
    try:
        from scipy.stats import spearmanr
        rho, _ = spearmanr(y_true, y_pred)
        spearman = float(rho)
    except Exception as e:
        spearman = None
        log(f"Spearman unavailable: {e}")
    log(f"Metrics → RMSE={rmse:.4f}, MAE={mae:.4f}, R2={r2:.4f}, Spearman={spearman}")
    return {"rmse": float(rmse), "mae": float(mae), "r2": float(r2), "spearman": spearman}


def main(args):
    t0 = time.perf_counter()
    log("========== TRAIN SCRIPT START ==========")
    log(f"Python: {sys.version.split()[0]}, NumPy: {np.__version__}")
    try:
        import sklearn
        log(f"scikit-learn: {sklearn.__version__}")
    except Exception:
        pass

    data_dir = Path(args.data_dir)
    out_dir  = Path(args.out_dir)
    log(f"Config → data_dir='{data_dir}', out_dir='{out_dir}', algo='{args.algo}', use_gpu={args.use_gpu}, seed={args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"Ensured output directory exists: {out_dir}")

    # Save run config for reproducibility
    run_cfg = {
        "data_dir": str(data_dir),
        "out_dir": str(out_dir),
        "algo": args.algo,
        "use_gpu": args.use_gpu,
        "seed": args.seed,
    }
    with open(out_dir / "run_config.json", "w") as f:
        json.dump(run_cfg, f, indent=2)
    log(f"Wrote run_config.json")

    # Load data (or create splits)
    t_load = time.perf_counter()
    X_train, y_train, X_val, y_val, X_test, y_test = load_splits_or_full(data_dir, seed=args.seed)
    log(f"Loaded splits in {time.perf_counter() - t_load:.2f}s")

    log("Final shapes after load:")
    _arr_info("X_train", X_train); _arr_info("y_train", y_train)
    _arr_info("X_val",   X_val);   _arr_info("y_val",   y_val)
    _arr_info("X_test",  X_test);  _arr_info("y_test",  y_test)
    _y_summary("y_train", y_train); _y_summary("y_val", y_val); _y_summary("y_test", y_test)

    # Build model
    t_build = time.perf_counter()
    model = build_model(args.algo, args.use_gpu, args.seed)
    log(f"Model built in {time.perf_counter() - t_build:.2f}s")

    # Ensure dtype compatibility
    X_train, X_val, X_test = _maybe_to_float32_for(args.algo, X_train, X_val, X_test)

    # Train
    t_train = time.perf_counter()
    if model.__class__.__name__ == "XGBRegressor":
        log("Training XGBoost with early stopping (eval_metric=rmse)...")
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
            early_stopping_rounds=75,   # old xgboost style as requested
        )
        best_it = getattr(model, "best_iteration", None)
        if best_it is not None:
            log(f"XGBoost best_iteration: {best_it}")
        else:
            log("XGBoost best_iteration not available (continuing).")
    else:
        log(f"Training {model.__class__.__name__}...")
        model.fit(X_train, y_train)
    log(f"Training time: {time.perf_counter() - t_train:.2f}s")

    # Evaluate
    t_eval = time.perf_counter()
    log("Predicting on train/val/test...")
    preds_train = model.predict(X_train); _arr_info("preds_train", preds_train)
    preds_val   = model.predict(X_val);   _arr_info("preds_val",   preds_val)
    preds_test  = model.predict(X_test);  _arr_info("preds_test",  preds_test)

    log("Evaluating metrics...")
    m_train = evaluate(y_train, preds_train)
    m_val   = evaluate(y_val,   preds_val)
    m_test  = evaluate(y_test,  preds_test)
    log(f"Evaluation time: {time.perf_counter() - t_eval:.2f}s")

    metrics = {"train": m_train, "val": m_val, "test": m_test}
    log("Metrics JSON:")
    log(json.dumps(metrics, indent=2))

    # Save artifacts
    log("Saving artifacts...")
    model_path = out_dir / f"{args.algo}_model.pkl"
    joblib.dump(model, model_path)
    log(f"Saved model → {model_path} ({_fmt_bytes(model_path.stat().st_size)})")

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    log(f"Saved metrics → {out_dir / 'metrics.json'} ({_fmt_bytes((out_dir/'metrics.json').stat().st_size)})")

    np.save(out_dir / "preds_train.npy", preds_train); log(f"Saved preds_train.npy")
    np.save(out_dir / "preds_val.npy",   preds_val);   log(f"Saved preds_val.npy")
    np.save(out_dir / "preds_test.npy",  preds_test);  log(f"Saved preds_test.npy")

    # CSV with y_true vs y_pred for test (plus convenient nM conversion)
    try:
        nm_test = np.power(10.0, 9.0 - preds_test)  # nM = 10^(9 - pX)
        with open(out_dir / "preds_test.csv", "w") as f:
            f.write("y_true_pX,y_pred_pX,y_pred_nM\n")
            for t, p, n in zip(y_test.tolist(), preds_test.tolist(), nm_test.tolist()):
                f.write(f"{t:.6f},{p:.6f},{n:.6f}\n")
        log(f"Saved preds_test.csv → {out_dir / 'preds_test.csv'} "
            f"({_fmt_bytes((out_dir/'preds_test.csv').stat().st_size)})")
        log(f"Test preds pX range: [{float(np.min(preds_test)):.3f}, {float(np.max(preds_test)):.3f}] ; "
            f"nM range: [{float(np.min(nm_test)):.3e}, {float(np.max(nm_test)):.3e}]")
    except Exception as e:
        log(f"Could not write preds_test.csv: {e}")

    # Save feature importances if available (tree models)
    try:
        if hasattr(model, "feature_importances_") and model.feature_importances_ is not None:
            fi = model.feature_importances_
            np.save(out_dir / "feature_importances.npy", fi)
            log(f"Saved feature_importances.npy ({_fmt_bytes((out_dir/'feature_importances.npy').stat().st_size)})")
            fi_topk = np.argsort(fi)[::-1][:10]
            log("Top-10 feature indices by importance: " + ", ".join(map(str, fi_topk)))
        else:
            log("Model does not expose feature_importances_ (skipping).")
    except Exception as e:
        log(f"Feature importances not saved: {e}")

    # Small helper text file with target units
    with open(out_dir / "README_targets.txt", "w") as f:
        f.write(
            "Targets are pX (e.g., pKi = -log10(M)).\n"
            "To convert predicted pX to nM: nM = 10^(9 - pX).\n"
            "Higher pX typically means stronger binding (lower molar concentration).\n"
        )
    log(f"Saved README_targets.txt")

    log(f"Total runtime: {time.perf_counter() - t0:.2f}s")
    log("✅ TRAIN SCRIPT COMPLETE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="../data/processed")
    parser.add_argument("--out_dir",  type=str, default="../models")
    parser.add_argument("--algo",     type=str, default="xgb", help="xgb|rf|ridge")
    parser.add_argument("--use_gpu",  action="store_true", help="Use GPU for XGBoost if available")
    parser.add_argument("--seed",     type=int, default=42)
    args = parser.parse_args()
    main(args)
