# src/train_xgb_sota.py
# Usage examples (PowerShell, from repo/src):
# 1) Fastest "best" (uses your precomputed splits + seed ensemble):
#    python train_xgb_sota.py `
#      --data_dir ../data/processed `
#      --out_dir ../models_xgb_sota `
#      --use_gpu `
#      --seeds 42,77,123 `
#      --n_estimators 4000 --early_stopping_rounds 200 --learning_rate 0.03 --max_depth 10 `
#      --subsample 0.9 --colsample_bytree 0.6 --min_child_weight 3 --reg_alpha 0.0 --reg_lambda 1.0
#
# 2) 5-fold CV (if you don't have train/val/test files; builds OOF predictions):
#    python train_xgb_sota.py `
#      --data_dir ../data/processed `
#      --out_dir ../models_xgb_cv5 `
#      --use_gpu `
#      --cv 5 --seeds 42,77 `
#      --n_estimators 4000 --early_stopping_rounds 200 --learning_rate 0.03 --max_depth 10 `
#      --subsample 0.9 --colsample_bytree 0.6 --min_child_weight 3 --reg_alpha 0.0 --reg_lambda 1.0

import argparse, json, os, sys, time
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import joblib

from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def log(msg: str): print(f"[xgb] {msg}", flush=True)

def fmt_bytes(nbytes:int)->str:
    units=["B","KB","MB","GB","TB"]; i=0; x=float(nbytes)
    while x>=1024 and i<len(units)-1: x/=1024.0; i+=1
    return f"{x:.2f} {units[i]}"

def arr_info(name:str, a:np.ndarray):
    if a is None: log(f"{name}: <None>"); return
    log(f"{name}: shape={a.shape}, dtype={a.dtype}, size={fmt_bytes(a.nbytes)}")

def y_summary(name:str, y:np.ndarray):
    log(f"{name}: min={float(np.min(y)):.4f}, max={float(np.max(y)):.4f}, "
        f"mean={float(np.mean(y)):.4f}, std={float(np.std(y)):.4f}")

def safe_rmse(y_true, y_pred):
    try:
        return mean_squared_error(y_true, y_pred, squared=False)
    except TypeError:
        return np.sqrt(mean_squared_error(y_true, y_pred))

def metrics_dict(y_true, y_pred):
    rmse = safe_rmse(y_true, y_pred)
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    try:
        from scipy.stats import spearmanr
        rho, _ = spearmanr(y_true, y_pred)
        spearman = float(rho)
    except Exception as e:
        spearman = None
        log(f"Spearman unavailable: {e}")
    return {"rmse": float(rmse), "mae": float(mae), "r2": float(r2), "spearman": spearman}

def load_splits_or_full(data_dir: Path):
    X_train_p=data_dir/"X_train.npy"; y_train_p=data_dir/"y_train.npy"
    X_val_p=data_dir/"X_val.npy";     y_val_p=data_dir/"y_val.npy"
    X_test_p=data_dir/"X_test.npy";   y_test_p=data_dir/"y_test.npy"
    if all(p.exists() for p in [X_train_p,y_train_p,X_val_p,y_val_p,X_test_p,y_test_p]):
        log("Found precomputed splits.")
        X_train=np.load(X_train_p); y_train=np.load(y_train_p)
        X_val=np.load(X_val_p);     y_val=np.load(y_val_p)
        X_test=np.load(X_test_p);   y_test=np.load(y_test_p)
        return (X_train, y_train, X_val, y_val, X_test, y_test, None, None)
    # Fallback: full arrays (for CV)
    X = np.load(data_dir/"fingerprints.npy")
    y = np.load(data_dir/"targets.npy")
    log("No splits found. Will use full arrays (enable --cv to run KFold).")
    return (None, None, None, None, None, None, X, y)

def cast_float32(*arrays):
    out=[]
    for a in arrays:
        if a is None: out.append(None); continue
        if a.dtype!=np.float32:
            out.append(a.astype(np.float32, copy=False))
        else:
            out.append(a)
    return tuple(out)

def make_model_xgb(args):
    import xgboost as xgb
    from xgboost import XGBRegressor
    log(f"XGBoost version: {xgb.__version__}")
    tree_method = "gpu_hist" if args.use_gpu else "hist"
    predictor   = "gpu_predictor" if args.use_gpu else None
    model = XGBRegressor(
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        min_child_weight=args.min_child_weight,
        reg_alpha=args.reg_alpha,
        reg_lambda=args.reg_lambda,
        objective="reg:squarederror",
        tree_method=tree_method,
        predictor=predictor,
        n_jobs=0,
        random_state=0,         # we'll set per-seed before fit
        eval_metric="rmse",
        verbosity=1,
        # Old XGBoost (1.x) accepts early_stopping_rounds in constructor too (no warning)
        early_stopping_rounds=args.early_stopping_rounds
    )
    return model

def fit_one_seed(model, X_tr, y_tr, X_val, y_val, seed:int, verbose_fit:bool):
    model.set_params(random_state=seed)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        verbose=verbose_fit
    )
    best_it = getattr(model, "best_iteration", None)
    if best_it is not None: log(f"seed {seed}: best_iteration={best_it}")
    return model

def save_json(path: Path, obj):
    with open(path, "w") as f: json.dump(obj, f, indent=2)
    log(f"wrote {path}")

def stack_mean(list_of_arrays: List[np.ndarray]) -> np.ndarray:
    return np.mean(np.stack(list_of_arrays, axis=0), axis=0)

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def train_with_splits(args, X_train, y_train, X_val, y_val, X_test, y_test):
    # Cast to float32 for XGB
    X_train, X_val, X_test = cast_float32(X_train, X_val, X_test)
    arr_info("X_train", X_train); arr_info("X_val", X_val); arr_info("X_test", X_test)
    y_summary("y_train", y_train); y_summary("y_val", y_val); y_summary("y_test", y_test)

    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else [42]
    per_seed_metrics = {}
    train_preds, val_preds, test_preds = [], [], []

    for seed in seeds:
        log(f"==== Training seed {seed} ====")
        model = make_model_xgb(args)
        t0=time.perf_counter()
        model = fit_one_seed(model, X_train, y_train, X_val, y_val, seed, args.verbose_fit)
        log(f"seed {seed}: train time {time.perf_counter()-t0:.2f}s")

        # Predict
        p_tr = model.predict(X_train).astype(np.float32)
        p_va = model.predict(X_val).astype(np.float32)
        p_te = model.predict(X_test).astype(np.float32)

        m_tr = metrics_dict(y_train, p_tr)
        m_va = metrics_dict(y_val,   p_va)
        m_te = metrics_dict(y_test,  p_te)
        per_seed_metrics[str(seed)] = {"train": m_tr, "val": m_va, "test": m_te}
        log(f"seed {seed} metrics: val RMSE={m_va['rmse']:.4f}, R2={m_va['r2']:.4f}, Spearman={m_va['spearman']}")

        # Save per-seed model + preds
        seed_dir = Path(args.out_dir)/f"seed_{seed}"
        ensure_dir(seed_dir)
        joblib.dump(model, seed_dir/f"xgb_model_seed{seed}.pkl")
        np.save(seed_dir/"preds_train.npy", p_tr)
        np.save(seed_dir/"preds_val.npy",   p_va)
        np.save(seed_dir/"preds_test.npy",  p_te)
        save_json(seed_dir/"metrics.json", {"train": m_tr, "val": m_va, "test": m_te})

        train_preds.append(p_tr); val_preds.append(p_va); test_preds.append(p_te)

    # Ensemble = mean of seed predictions
    ens_tr = stack_mean(train_preds)
    ens_va = stack_mean(val_preds)
    ens_te = stack_mean(test_preds)

    ens_metrics = {
        "train": metrics_dict(y_train, ens_tr),
        "val":   metrics_dict(y_val,   ens_va),
        "test":  metrics_dict(y_test,  ens_te),
    }
    log("=== Ensemble metrics ===")
    log(json.dumps(ens_metrics, indent=2))

    # Save ensemble artifacts
    np.save(Path(args.out_dir)/"preds_train_ens.npy", ens_tr)
    np.save(Path(args.out_dir)/"preds_val_ens.npy",   ens_va)
    np.save(Path(args.out_dir)/"preds_test_ens.npy",  ens_te)
    save_json(Path(args.out_dir)/"metrics_ensemble.json", ens_metrics)
    save_json(Path(args.out_dir)/"metrics_per_seed.json", per_seed_metrics)

    # Convenience CSV (test)
    try:
        with open(Path(args.out_dir)/"preds_test_ens.csv", "w") as f:
            f.write("y_true_pX,y_pred_pX,y_pred_nM\n")
            nm = np.power(10.0, 9.0 - ens_te)
            for t, p, n in zip(y_test.tolist(), ens_te.tolist(), nm.tolist()):
                f.write(f"{t:.6f},{p:.6f},{n:.6f}\n")
        log("wrote preds_test_ens.csv")
    except Exception as e:
        log(f"could not write preds_test_ens.csv: {e}")

def train_with_cv(args, X, y):
    # KFold CV (shuffle)
    k = args.cv
    if k <= 1:
        # fallback: make our own small val split
        log("cv<=1, making a simple 80/20 split for training.")
        X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=42)
        X_tr, X_va = cast_float32(X_tr, X_va)
        model = make_model_xgb(args)
        model = fit_one_seed(model, X_tr, y_tr, X_va, y_va, seed=42, verbose_fit=args.verbose_fit)

        p_tr = model.predict(X_tr).astype(np.float32)
        p_va = model.predict(X_va).astype(np.float32)
        save_json(Path(args.out_dir)/"metrics_simple.json",
                  {"train": metrics_dict(y_tr, p_tr), "val": metrics_dict(y_va, p_va)})
        joblib.dump(model, Path(args.out_dir)/"xgb_model_simple.pkl")
        return

    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    oof_pred = np.zeros_like(y, dtype=np.float32)
    fold_metrics = []
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else [42]

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X, y), 1):
        log(f"==== Fold {fold}/{k} ====")
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]
        X_tr, X_va = cast_float32(X_tr, X_va)
        arr_info("X_tr", X_tr); arr_info("X_va", X_va)
        y_summary("y_tr", y_tr); y_summary("y_va", y_va)

        # optional seed ensemble per fold
        preds_va_seeds = []
        for seed in seeds:
            model = make_model_xgb(args)
            t0=time.perf_counter()
            model = fit_one_seed(model, X_tr, y_tr, X_va, y_va, seed, args.verbose_fit)
            log(f"fold {fold} seed {seed}: train time {time.perf_counter()-t0:.2f}s")
            pv = model.predict(X_va).astype(np.float32)
            preds_va_seeds.append(pv)
            # save each fold/seed model
            fold_dir = Path(args.out_dir)/f"fold_{fold}_seed_{seed}"
            ensure_dir(fold_dir)
            joblib.dump(model, fold_dir/f"xgb_model_fold{fold}_seed{seed}.pkl")

        pv_ens = stack_mean(preds_va_seeds)
        oof_pred[va_idx] = pv_ens
        fm = metrics_dict(y_va, pv_ens)
        fold_metrics.append(fm)
        save_json(Path(args.out_dir)/f"metrics_fold_{fold}.json", fm)

    # OOF metrics
    oof_metrics = metrics_dict(y, oof_pred)
    log("=== OOF metrics (CV ensemble) ===")
    log(json.dumps(oof_metrics, indent=2))
    save_json(Path(args.out_dir)/"metrics_oof.json", oof_metrics)
    np.save(Path(args.out_dir)/"preds_oof.npy", oof_pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="../data/processed")
    ap.add_argument("--out_dir",  type=str, default="../models_xgb_sota")
    ap.add_argument("--use_gpu",  action="store_true")
    ap.add_argument("--seeds",    type=str, default="42", help="comma-separated seeds, e.g. 42,77,123")
    ap.add_argument("--cv",       type=int, default=0, help="K for KFold; 0 uses precomputed splits")
    # XGBoost hyperparameters
    ap.add_argument("--n_estimators", type=int, default=4000)
    ap.add_argument("--early_stopping_rounds", type=int, default=200)
    ap.add_argument("--learning_rate", type=float, default=0.03)
    ap.add_argument("--max_depth", type=int, default=10)
    ap.add_argument("--subsample", type=float, default=0.9)
    ap.add_argument("--colsample_bytree", type=float, default=0.6)
    ap.add_argument("--min_child_weight", type=float, default=3.0)
    ap.add_argument("--reg_alpha", type=float, default=0.0)
    ap.add_argument("--reg_lambda", type=float, default=1.0)
    ap.add_argument("--verbose_fit", action="store_true", help="Print XGBoost eval progress during fit")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir/"run_config.json", vars(args))

    X_train, y_train, X_val, y_val, X_test, y_test, X_full, y_full = load_splits_or_full(Path(args.data_dir))

    if X_train is not None:
        log("Using precomputed train/val/test splits.")
        train_with_splits(args, X_train, y_train, X_val, y_val, X_test, y_test)
    else:
        if args.cv <= 1:
            log("No splits found and --cv not set. Using a quick 80/20 holdout.")
        log("Using CV / holdout path.")
        train_with_cv(args, X_full, y_full)

    log("✅ Done.")


if __name__ == "__main__":
    main()
