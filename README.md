# AffinityNet

> **GPU-accelerated classical ML pipeline for predicting molecular binding affinities (pKi/pKd/pIC50 → pX) from RDKit-derived Morgan (ECFP) fingerprints.**

<div align="center">
  
**Status:** Active • **License:** MIT  
**Stack:** Python • RDKit • NumPy • scikit-learn • XGBoost (GPU)  
**OS:** Windows / Linux / macOS • **GPU:** NVIDIA CUDA recommended (e.g., RTX 4060)

</div>

---

## ✨ Highlights

- 🧪 **Clean data pipeline**: Merge Ki/Kd/IC50/EC50 tables → standardized **pX** target with strict filtering \[3, 13\].  
- 🧬 **Chem informatics ready**: SMILES canonicalization, ligand dedup (± target), ECFP4 (2048-bit) features.  
- ⚡ **Fast training**: **GPU-accelerated XGBoost** (`gpu_hist`) with early stopping + **seed ensembling**.  
- 📦 **Reproducible**: Deterministic splits, config snapshots, and artifact dumps.  
- 📈 **Robust evaluation**: RMSE, MAE, R², **Spearman** (ranking), parity charts (optional).

---

## 📊 Current Baseline (Test Set)

- **RMSE:** `1.109` pX  
- **MAE:** `0.865` pX  
- **R²:** `0.466`  
- **Spearman:** `0.678`  

> Note: 1 pX ≈ 10× difference in molar affinity. RMSE ~1.1 is a strong classical baseline on large BindingDB-style datasets using plain fingerprints.

---

## 🗂️ Repository Structure

```
AffinityNet/
├─ src/
│  ├─ preprocess.py           # Data merge → clean → canonicalize → fingerprint → (optional) splits
│  ├─ train_model.py          # Baseline trainer (XGB / RF / Ridge) with verbose logging
│  ├─ train_xgb_sota.py       # Tuned XGB trainer (GPU, early stopping, seed ensemble, CV)
│  └─ (optional) evaluate_model.py  # Plotting utilities (parity, residuals, importances)
├─ data/                      # (ignored) raw/processed data; see Data Layout
├─ models/                    # (ignored) saved models & artifacts (per run)
├─ README.md                  # You are here
└─ .gitignore
```

> The `data/` and `models/` directories are ignored by default. Keep a `.gitkeep` if you want the folders tracked empty.

---

## 🔧 Setup

### 1) Create environment

#### Conda (recommended)

```bash
conda create -n affinitynet python=3.12 -y
conda activate affinitynet

# Core
pip install numpy pandas scikit-learn tqdm joblib

# RDKit (choose one based on your platform)
# Conda Forge (recommended)
conda install -c conda-forge rdkit -y

# XGBoost (GPU build if you have CUDA)
pip install xgboost==1.7.6  # stable with early_stopping in fit
# If CUDA is set up, gpu_hist will be used automatically when requested
```

> **Windows CUDA note:** Install the appropriate NVIDIA driver + CUDA runtime. If GPU is unavailable, the code will still run using CPU (`hist`) but slower.

### 2) Clone

```bash
git clone https://github.com/Vatsal212005/AffinityNet.git
cd AffinityNet
```

---

## 📁 Data Layout

Place your raw TSV files under `data/raw/` with names:
```
Ki_bind.tsv, Kd_bind.tsv, IC50_bind.tsv, EC50_bind.tsv
```

The preprocessing script will generate processed artifacts in `data/processed/`:
```
clean_bindingdb.csv
fingerprints.npy        # shape (N, 2048) uint8 → cast to float for XGB
targets.npy             # shape (N,) float32 pX
smiles.txt
(X_train.npy, y_train.npy, X_val.npy, y_val.npy, X_test.npy, y_test.npy)  # if --make_splits
preprocess_report.txt
```

---

## 🧼 Preprocessing

From the project root:

```bash
cd src
python preprocess.py \
  --raw_dir ../data/raw \
  --out_dir ../data/processed \
  --make_splits \
  --max_rows 250000 \
  --nbits 2048 --radius 2
```

**Key steps performed**

1. Load all `*_bind.tsv` files found.  
2. Auto-detect columns (`SMILES`, `affinity/pX`, optional `target_id/sequence`).  
3. Filter pX ∈ \[3, 13\], drop NaNs, remove suspiciously long SMILES.  
4. Parallel **SMILES canonicalization** and **deduplication** (ligand ± target).  
5. Optional **row cap** for memory safety with stratified sampling.  
6. Parallel **Morgan (ECFP4)** fingerprinting to 2048-bit vectors.  
7. Save `fingerprints.npy`, `targets.npy`, `clean_bindingdb.csv`.  
8. Optional stratified **train/val/test** splits (80/10/10).

> Use `--workers` (if added in your version) to control parallelism. On Windows, avoid oversubscribing cores when RAM is limited.

---

## 🏋️ Training

### A) Baseline trainer

Run the chatty baseline trainer (XGBoost / RandomForest / Ridge).

```bash
cd src

# XGBoost (GPU)
python train_model.py \
  --data_dir ../data/processed \
  --out_dir ../models_xgb \
  --algo xgb \
  --use_gpu

# RandomForest (CPU)
python train_model.py \
  --data_dir ../data/processed \
  --out_dir ../models_rf \
  --algo rf

# Ridge (CPU)
python train_model.py \
  --data_dir ../data/processed \
  --out_dir ../models_ridge \
  --algo ridge
```

Outputs:
```
model.pkl
metrics.json
preds_{train,val,test}.npy
preds_test.csv           # y_true, y_pred, y_pred_nM
feature_importances.npy  # tree-based models
README_targets.txt
```

### B) **SoTA XGBoost** (seed ensemble, early stopping, optional CV)

```bash
cd src
python train_xgb_sota.py \
  --data_dir ../data/processed \
  --out_dir ../models_xgb_sota \
  --use_gpu \
  --seeds 42,77,123 \
  --n_estimators 8000 \
  --early_stopping_rounds 300 \
  --learning_rate 0.03 \
  --max_depth 10 \
  --subsample 0.9 \
  --colsample_bytree 0.6 \
  --min_child_weight 3 \
  --reg_alpha 0.0 \
  --reg_lambda 1.0 \
  --verbose_fit
```

This trains 3 independent seeds and averages predictions for a stable **ensemble** score. It also writes per-seed artifacts to `out_dir/seed_*` and an `metrics_ensemble.json` at the top level.

---

## 📈 Evaluation & Visualization (Optional)

You can create a quick parity plot (true vs predicted pX) and residual distribution using a simple notebook or a script like:

```python
import numpy as np, matplotlib.pyplot as plt

y_test = np.load("../data/processed/y_test.npy")
y_pred = np.load("../models_xgb_sota/preds_test_ens.npy")  # or preds_test.npy from baseline

plt.figure()
plt.scatter(y_test, y_pred, s=4, alpha=0.25)
plt.plot([3,13],[3,13],"--")
plt.xlabel("True pX"); plt.ylabel("Predicted pX")
plt.title("AffinityNet — Predicted vs True (Test)")
plt.tight_layout(); plt.show()
```

For feature importances from tree-based models:
```python
import numpy as np, matplotlib.pyplot as plt
fi = np.load("../models_xgb/feature_importances.npy")
plt.plot(np.sort(fi)[::-1][:50])
plt.title("Top-50 Feature Importances (XGBoost)")
plt.tight_layout(); plt.show()
```

---

## 🧪 Reproducibility Notes

- All scripts log key shapes, dtypes, and parameter choices.  
- Preprocessing writes a `preprocess_report.txt` with dataset stats and output paths.  
- Trainers write `run_config.json` and per-run `metrics.json`.  
- Use the provided **train/val/test** split files to ensure metric comparability across runs.  

---

## 🧠 Tips for Better Results

- **GPU on**: Ensure the `--use_gpu` flag is set and CUDA is available (`nvidia-smi`).  
- **More rounds, small LR**: `--n_estimators 6000-8000` with `--learning_rate 0.03` + early stopping often improves RMSE slightly.  
- **Seed ensemble**: `--seeds 42,77,123` makes results stabler and usually improves Spearman.  
- **Memory**: 200k × 2048 float32 ≈ ~1.5 GB; ensure enough RAM/GPU memory (casts are automatic for XGBoost).  
- **Sanity check**: Always verify the pX histogram and split distributions if you change filters or sampling.  

---

## 🛠️ Troubleshooting

- **XGBoost early stopping warning**: On 1.x you can set `early_stopping_rounds` in constructor. On 2.x use callbacks.  
- **Spearman missing**: `scipy` not installed. Install with `pip install scipy`.  
- **Low GPU utilization**: Check CUDA install, drivers, and that `--use_gpu` is passed.  
- **Split error (stratify bins)**: The trainer falls back to random splits if any bin has < 2 samples.  

---

## 🔒 License

MIT — see `LICENSE`.

---

## 🙌 Acknowledgements

This project uses open-source tooling from the Python, RDKit, scikit-learn, and XGBoost communities.
