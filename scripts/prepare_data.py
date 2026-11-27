"""Turn the raw files in data/raw/ into data/processed/<NAME>.npz (standardized numeric X, group ids g).

The numeric attributes and the protected attribute of every dataset are listed in the functions below.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from figmeans.data import PROCESSED, standardize  # noqa: E402

RAW = os.path.join(ROOT, "data", "raw")
os.makedirs(PROCESSED, exist_ok=True)


def find(pattern):
    hits = glob.glob(os.path.join(RAW, "**", pattern), recursive=True)
    if not hits:
        raise FileNotFoundError(pattern)
    return sorted(hits, key=len)[0]


def save(name, X, g, names):
    X = standardize(np.asarray(X, dtype=np.float64))
    codes, uniq = pd.factorize(pd.Series(g), sort=True)
    np.savez_compressed(os.path.join(PROCESSED, f"{name}.npz"), X=X, g=codes.astype(np.int64),
                        group_names=np.array(uniq, dtype=object))
    print(f"{name:10s} n={len(X):8d} d={X.shape[1]:3d} groups={dict(zip(uniq, np.bincount(codes)))}")


def bank():           # bank.csv (4,521 rows); protected: marital
    df = pd.read_csv(find("bank.csv"), sep=";")
    cols = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
    save("Bank", df[cols].values, df["marital"].values, cols)


def census():         # Adult training split (32,561 rows); protected: sex
    df = pd.read_csv(find("adult.data"), header=None, skipinitialspace=True, na_values="?")
    df = df.dropna(subset=[9])
    cols = [0, 2, 4, 10, 11, 12]
    save("Census", df[cols].values, df[9].values, cols)


def creditcard():     # 30,000 rows; protected: SEX
    path = find("default of credit card clients.xls")
    df = pd.read_excel(path, header=1)
    cols = ["LIMIT_BAL", "AGE"] + [f"BILL_AMT{i}" for i in range(1, 7)] + [f"PAY_AMT{i}" for i in range(1, 7)]
    save("Creditcard", df[cols].values, df["SEX"].values, cols)


def diabetes():       # 101,766 rows; protected: gender
    df = pd.read_csv(find("diabetic_data.csv"))
    df = df[df["gender"].isin(["Male", "Female"])]
    cols = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
            "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
    save("Diabetes", df[cols].values, df["gender"].values, cols)


def census1990():     # 2,458,285 rows; protected: iSex
    path = find("USCensus1990.data.txt")
    df = pd.read_csv(path)
    cols = [c for c in df.columns if c not in ("caseid", "iSex")]
    save("Census1990", df[cols].values, df["iSex"].values, cols)


if __name__ == "__main__":
    for fn in [bank, census, creditcard, diabetes, census1990]:
        try:
            fn()
        except FileNotFoundError as e:
            print(f"{fn.__name__}: raw file {e} not found, skipped")
