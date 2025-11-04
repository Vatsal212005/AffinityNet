# src/preprocess.py
# Usage:
#   cd src
#   python preprocess.py --raw_dir ../data/raw --out_dir ../data/processed --make_splits
# Common tweaks:
#   --max_rows 300000            # cap processed rows for memory-safety (default 250k)
#   --nbits 2048 --radius 2      # Morgan FP settings
#   --workers 12                 # force worker count (defaults to os.cpu_count())

import argparse
import os
import json
from typing import List, Optional, Iterable, Callable
import math
import time
from functools import partial

import numpy as np
import pandas as pd

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger
from rdkit import DataStructs  # <-- important: reliable ConvertToNumpyArray import

# Silence RDKit warnings like "Explicit valence..."
RDLogger.DisableLog("rdApp.*")

# Optional progress bar
try:
    from tqdm import tqdm
    TQDM = True
except Exception:
    TQDM = False
    def tqdm(x, **kwargs):  # fallback no-op
        return x

from concurrent.futures import ProcessPoolExecutor, as_completed


PREFERRED_FILES = ["Ki_bind.tsv", "Kd_bind.tsv", "IC50_bind.tsv", "EC50_bind.tsv"]

# Column candidates (your files: smiles, affinity)
SMILES_CANDS = ["smiles", "compound_iso_smiles", "Ligand SMILES", "SMILES"]
PX_CANDS = ["affinity", "pKi", "pKd", "pIC50", "pEC50"]  # "affinity" already pX in your dataset
TARGET_ID_CANDS = ["target_id", "BindingDB Target Chain", "target", "UniProt", "uniprot_id"]
TARGET_SEQ_CANDS = ["target_seq", "target_sequence", "sequence"]

DEFAULT_NBITS = 2048
DEFAULT_RADIUS = 2
RANDOM_SEED = 42

# Conservative default cap to avoid multi-GB arrays for first run
DEFAULT_MAX_ROWS = 250_000


def log(msg: str):
    print(f"[preprocess] {msg}", flush=True)


def first_present(df: pd.DataFrame, cands: List[str]) -> Optional[str]:
    for c in cands:
        if c in df.columns:
            return c
    return None


def safe_mol_from_smiles(smi: str) -> Optional[Chem.Mol]:
    try:
        return Chem.MolFromSmiles(smi)
    except Exception:
        return None


def canonicalize_smiles_one(smi: str) -> Optional[str]:
    try:
        mol = safe_mol_from_smiles(smi)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


def smiles_to_morgan_fp_one(smi: str, radius: int, nbits: int) -> Optional[np.ndarray]:
    try:
        mol = safe_mol_from_smiles(smi)
        if mol is None:
            return None
        bv = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)
        arr = np.zeros((nbits,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(bv, arr)  # use rdkit.DataStructs
        return arr
    except Exception:
        return None


def proc_map(func: Callable, items: List, max_workers: int, label: str) -> list:
    """
    **Process**-parallel map with tqdm + milestone logs.
    Uses chunksize tuned to reduce IPC overhead.
    """
    n = len(items)
    if n == 0:
        return []

    # sensible chunksize: more items per chunk for fewer IPC calls
    chunksize = max(1000, n // (max(1, max_workers) * 16))
    log(f"{label}: ProcessPoolExecutor with workers={max_workers}, chunksize={chunksize}, n={n:,}")

    results = []
    start = time.time()
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        iterator = ex.map(func, items, chunksize=chunksize)
        if TQDM:
            for r in tqdm(iterator, total=n, desc=label):
                results.append(r)
        else:
            # Fallback milestone logs at 10% increments
            next_mark = 0.1
            for i, r in enumerate(iterator, 1):
                results.append(r)
                progress = i / n
                if progress >= next_mark:
                    elapsed = time.time() - start
                    rate = i / max(elapsed, 1e-6)
                    eta = (n - i) / max(rate, 1e-6)
                    log(f"{label}: {int(next_mark*100)}% ({i:,}/{n:,}) | "
                        f"{rate:,.0f} it/s | ETA ~ {int(eta)}s")
                    next_mark += 0.1
    elapsed = time.time() - start
    log(f"{label}: done in {elapsed:.1f}s, ~{n/max(elapsed,1):,.0f} it/s")
    return results


def load_concat_tsv(raw_dir: str) -> pd.DataFrame:
    frames = []
    for fname in PREFERRED_FILES:
        fpath = os.path.join(raw_dir, fname)
        if os.path.exists(fpath):
            log(f"Loading {fname}")
            df = pd.read_csv(fpath, sep="\t", low_memory=False)
            df["source_file"] = fname
            frames.append(df)
        else:
            log(f"Skip missing: {fname}")
    if not frames:
        raise FileNotFoundError("No expected TSV files found in data/raw.")
    return pd.concat(frames, ignore_index=True)


def main(raw_dir: str, out_dir: str, nbits: int, radius: int, make_splits: bool, max_rows: int, workers: int):
    os.makedirs(out_dir, exist_ok=True)
    workers = workers or os.cpu_count() or 1

    # 1) Load all TSVs
    data = load_concat_tsv(raw_dir)
    total_rows = len(data)
    log(f"Loaded rows: {total_rows:,}")

    # 2) Identify columns
    smiles_col = first_present(data, SMILES_CANDS)
    if smiles_col is None:
        raise KeyError(f"Could not find SMILES column among: {SMILES_CANDS}")

    px_col = first_present(data, PX_CANDS)
    if px_col is None:
        raise KeyError(f"Could not find a pX/affinity column among: {PX_CANDS}")

    tgt_id_col = first_present(data, TARGET_ID_CANDS)
    tgt_seq_col = first_present(data, TARGET_SEQ_CANDS)

    # 3) Reduce to needed columns and clean types
    keep_cols = {smiles_col, px_col, "source_file"}
    if tgt_id_col:
        keep_cols.add(tgt_id_col)
    if tgt_seq_col:
        keep_cols.add(tgt_seq_col)

    data = data[list(keep_cols)].copy()
    data.rename(
        columns={
            smiles_col: "smiles",
            px_col: "pX",
            **({tgt_id_col: "target_id"} if tgt_id_col else {}),
            **({tgt_seq_col: "target_sequence"} if tgt_seq_col else {}),
        },
        inplace=True,
    )

    # 4) Numeric target & plausibility filter (pX ~ 3..13)
    data["pX"] = pd.to_numeric(data["pX"], errors="coerce")
    before = len(data)
    data = data.dropna(subset=["smiles", "pX"])
    log(f"Rows after dropping NaN in smiles/pX: {len(data):,} (dropped {before - len(data):,})")

    before = len(data)
    data = data[data["pX"].between(3.0, 13.0)]
    log(f"Rows after pX range filter [3,13]: {len(data):,} (dropped {before - len(data):,})")

    if len(data) == 0:
        report = {
            "rows_total": int(total_rows),
            "rows_clean": 0,
            "nbits": nbits,
            "radius": radius,
            "note": "No rows survived pX filtering or missing columns.",
            "files_loaded": [f for f in PREFERRED_FILES if os.path.exists(os.path.join(raw_dir, f))],
        }
        with open(os.path.join(out_dir, "preprocess_report.txt"), "w", encoding="utf-8") as f:
            f.write(json.dumps(report, indent=2))
        log("No valid data to process. Exiting gracefully.")
        return

    # (Optional) Skip absurdly long tokens (rare corrupted entries)
    data = data[data["smiles"].str.len() < 200]

    # 5) Parallel canonicalization (PROCESSES; saturates CPU)
    smiles_list = data["smiles"].astype(str).tolist()
    log("Canonicalizing SMILES (process-parallel)...")
    can = proc_map(canonicalize_smiles_one, smiles_list, max_workers=workers, label="Canonicalization")
    data["smiles_canonical"] = can

    before = len(data)
    data = data.dropna(subset=["smiles_canonical"])
    log(f"Rows with valid canonical SMILES: {len(data):,} (dropped {before - len(data):,})")

    # 6) Deduplicate (ligand or ligand+target)
    dedup_keys = ["smiles_canonical"] + (["target_id"] if "target_id" in data.columns else [])
    data = data.sort_values("pX", ascending=False).drop_duplicates(subset=dedup_keys, keep="first")
    log(f"After dedup: {len(data):,} unique entities by {dedup_keys}")

    # 7) Memory safety: cap rows if too large
    if len(data) > max_rows:
        log(f"Sampling down to max_rows={max_rows:,} for memory-safety...")
        # stratified sample by coarse pX bins to preserve distribution
        bins = np.clip(((data["pX"] - data["pX"].min()) /
                        (data["pX"].max() - data["pX"].min() + 1e-8) * 10).astype(int), 0, 10)
        data["__bin"] = bins
        # per-bin proportional sample
        sampled_idx = []
        rng = np.random.default_rng(RANDOM_SEED)
        for b in sorted(data["__bin"].unique()):
            part = data[data["__bin"] == b]
            k = int(round(len(part) / len(data) * max_rows))
            if k > 0:
                sampled_idx.extend(rng.choice(part.index.values, size=min(k, len(part)), replace=False).tolist())
        data = data.loc[sorted(set(sampled_idx))].drop(columns=["__bin"])
        log(f"Sampled rows: {len(data):,}")

    # 8) Parallel fingerprinting (PROCESSES)
    log("Generating Morgan fingerprints (process-parallel)...")
    smi_can = data["smiles_canonical"].tolist()
    fp_func = partial(smiles_to_morgan_fp_one, radius=radius, nbits=nbits)
    fps = proc_map(fp_func, smi_can, max_workers=workers, label="Fingerprinting")

    data["__fp_ok"] = [x is not None for x in fps]
    bad = (~data["__fp_ok"]).sum()
    if bad:
        log(f"Fingerprint failures: {bad}. Dropping those rows.")
    data = data[data["__fp_ok"]].drop(columns=["__fp_ok"])
    fps = [x for x in fps if x is not None]

    if len(data) == 0 or len(fps) == 0:
        report = {
            "rows_total": int(total_rows),
            "rows_clean": 0,
            "nbits": nbits,
            "radius": radius,
            "note": "All molecules failed fingerprint generation.",
        }
        with open(os.path.join(out_dir, "preprocess_report.txt"), "w", encoding="utf-8") as f:
            f.write(json.dumps(report, indent=2))
        log("No valid fingerprints generated. Exiting gracefully.")
        return

    X = np.vstack(fps).astype(np.uint8)  # shape (N, nbits)
    y = data["pX"].values.astype(np.float32)

    # 9) Save artifacts
    tidy_cols = ["smiles_canonical", "pX", "source_file"]
    if "target_id" in data.columns:
        tidy_cols.append("target_id")
    if "target_sequence" in data.columns:
        tidy_cols.append("target_sequence")

    tidy = data[tidy_cols].rename(columns={"smiles_canonical": "smiles"})
    csv_path = os.path.join(out_dir, "clean_bindingdb.csv")
    tidy.to_csv(csv_path, index=False)
    log(f"Wrote CSV: {csv_path} ({len(tidy):,} rows)")

    np.save(os.path.join(out_dir, "fingerprints.npy"), X)
    np.save(os.path.join(out_dir, "targets.npy"), y)
    with open(os.path.join(out_dir, "smiles.txt"), "w", encoding="utf-8") as f:
        for s in tidy["smiles"].tolist():
            f.write(s + "\n")

    # 10) Optional splits
    # 10) Optional splits
    split_paths = {}
    if make_splits:
        from sklearn.model_selection import train_test_split

        # stratified binning by pX
        bins = np.clip(((y - y.min()) / (y.max() - y.min() + 1e-8) * 10).astype(int), 0, 10)
        unique_bins, counts = np.unique(bins, return_counts=True)
        too_small = (counts < 2).any()
        stratify_flag = None if too_small else bins

        if too_small:
            log("⚠️  Some pX bins have <2 samples — falling back to non-stratified split.")

        X_train, X_tmp, y_train, y_tmp = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=stratify_flag
        )

        bins_tmp = np.clip(((y_tmp - y_tmp.min()) / (y_tmp.max() - y_tmp.min() + 1e-8) * 10).astype(int), 0, 10)
        unique_bins_tmp, counts_tmp = np.unique(bins_tmp, return_counts=True)
        too_small_tmp = (counts_tmp < 2).any()
        stratify_flag_tmp = None if too_small_tmp else bins_tmp

        if too_small_tmp:
            log("⚠️  Some bins in val/test split have <2 samples — using random split.")

        X_val, X_test, y_val, y_test = train_test_split(
            X_tmp, y_tmp, test_size=0.5, random_state=RANDOM_SEED, stratify=stratify_flag_tmp
        )

        np.save(os.path.join(out_dir, "X_train.npy"), X_train)
        np.save(os.path.join(out_dir, "y_train.npy"), y_train)
        np.save(os.path.join(out_dir, "X_val.npy"),   X_val)
        np.save(os.path.join(out_dir, "y_val.npy"),   y_val)
        np.save(os.path.join(out_dir, "X_test.npy"),  X_test)
        np.save(os.path.join(out_dir, "y_test.npy"),  y_test)

        split_paths = {
            "X_train": "X_train.npy", "y_train": "y_train.npy",
            "X_val": "X_val.npy", "y_val": "y_val.npy",
            "X_test": "X_test.npy", "y_test": "y_test.npy",
        }
        log("Saved splits: train/val/test")

    # 11) Report
    report = {
        "rows_total": int(total_rows),
        "rows_clean": int(len(tidy)),
        "nbits": nbits,
        "radius": radius,
        "mean_pX": float(np.mean(y)),
        "std_pX": float(np.std(y)),
        "min_pX": float(np.min(y)),
        "max_pX": float(np.max(y)),
        "files_loaded": [f for f in PREFERRED_FILES if os.path.exists(os.path.join(raw_dir, f))],
        "outputs": {
            "csv": os.path.relpath(csv_path, out_dir),
            "fingerprints": "fingerprints.npy",
            "targets": "targets.npy",
            "smiles": "smiles.txt",
            **split_paths
        }
    }
    with open(os.path.join(out_dir, "preprocess_report.txt"), "w", encoding="utf-8") as f:
        f.write(json.dumps(report, indent=2))

    log(f"Saved features: {X.shape}, targets: {y.shape}")
    log("✅ Preprocessing complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=str, default="../data/raw")
    parser.add_argument("--out_dir", type=str, default="../data/processed")
    parser.add_argument("--nbits", type=int, default=DEFAULT_NBITS)
    parser.add_argument("--radius", type=int, default=DEFAULT_RADIUS)
    parser.add_argument("--make_splits", action="store_true")
    parser.add_argument("--max_rows", type=int, default=DEFAULT_MAX_ROWS,
                        help="Cap number of rows post-dedup to keep memory usage reasonable (default 250k).")
    parser.add_argument("--workers", type=int, default=0,
                        help="Number of process workers (default: os.cpu_count()).")
    args = parser.parse_args()

    main(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        nbits=args.nbits,
        radius=args.radius,
        make_splits=args.make_splits,
        max_rows=args.max_rows,
        workers=args.workers,
    )
