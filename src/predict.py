# src/predict.py
# Usage:
#   python predict.py --model ../models/xgb_model.pkl --smiles "Cc1ccccc1"
#
# It computes the same Morgan fingerprint as preprocess.py (radius=2, nBits=2048),
# runs the saved model, and prints:
#   - predicted pX
#   - approximate affinity in nM (nM = 10^(9 - pX))

import argparse
import math
import joblib
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

NBITS = 2048
RADIUS = 2

def smiles_to_fp(smi: str, radius: int = RADIUS, nbits: int = NBITS) -> np.ndarray:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise ValueError("Invalid SMILES.")
    bv = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)
    arr = np.zeros((nbits,), dtype=np.uint8)
    Chem.DataStructs.ConvertToNumpyArray(bv, arr)
    return arr

def main(args):
    model = joblib.load(args.model)
    X = smiles_to_fp(args.smiles)[None, :]  # shape (1, 2048)
    pX = float(model.predict(X)[0])  # predicted pX

    # Convert pX to nM (pX = -log10(M))
    # Molar = 10^(-pX); nM = Molar * 1e9 => nM = 10^(9 - pX)
    affinity_nM = 10 ** (9 - pX)

    print(f"SMILES: {args.smiles}")
    print(f"Predicted pX: {pX:.4f}")
    print(f"Approx affinity: {affinity_nM:.2f} nM  (lower is stronger)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to saved model .pkl")
    parser.add_argument("--smiles", type=str, required=True, help="Input SMILES string")
    args = parser.parse_args()
    main(args)
