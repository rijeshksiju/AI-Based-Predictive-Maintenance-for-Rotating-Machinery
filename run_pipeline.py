#!/usr/bin/env python3
"""
AI-Based Predictive Maintenance for Rotating Machinery
Bearing health classification (Healthy / Faulty) on the NASA IMS Bearings dataset.

USAGE
  1. Download IMS.zip from https://data.nasa.gov/dataset/ims-bearings and unzip it
     (it contains 1st_test, 2nd_test, 3rd_test; some archives nest them inside .rar files).
  2. Run:
       python run_pipeline.py --data_dir "path/to/2nd_test" --channel 0
  3. Everything the report needs is written to ./results/ :
       results.json, features.csv, confusion matrices, feature importance,
       class distribution and RMS-trend figures.

DEFAULTS (change with arguments, then state the change in the report)
  Test set   : IMS 2nd test (4 bearings, 1 channel each, 984 files, 20 kHz, 20,480 points/file,
               snapshot every 10 min; Bearing 1 failed with an outer-race defect).
  Channel    : 0  (Bearing 1).
  Window     : 2048 samples, non-overlapping (10 windows per file).
  Labels     : files are sorted by timestamp (the file name).
               first 50% of files  -> Healthy
               last  10% of files  -> Faulty
               middle 40%          -> excluded (transition / degradation zone)
  Splits     : (A) random stratified 80:20 row split, seed 42   (the split in the intermediate report)
               (B) chronological file-wise 80:20 split inside each class (no window of a file is
                   shared between train and test, test files are later in time than train files)
  Models     : Random Forest (200 trees, balanced class weights, seed 42) + two simple baselines
               (Decision Tree, Logistic Regression).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import kurtosis, skew, entropy
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["mean", "std", "rms", "kurtosis", "skewness",
            "entropy", "peak_to_peak", "crest_factor"]
SEED = 42


def extract_features(signal, bins=32):
    """Eight statistical features from one vibration window."""
    x = np.asarray(signal, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        raise ValueError("empty window after cleaning")
    rms = float(np.sqrt(np.mean(np.square(x))))
    hist, _ = np.histogram(x, bins=bins)
    p = hist.astype(float)
    p = p / p.sum()
    p = p[p > 0]
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "rms": rms,
        "kurtosis": float(kurtosis(x, fisher=True, bias=False)),
        "skewness": float(skew(x, bias=False)),
        "entropy": float(entropy(p)),
        "peak_to_peak": float(np.max(x) - np.min(x)),
        "crest_factor": float(np.max(np.abs(x)) / rms) if rms > 0 else 0.0,
    }


def build_feature_table(data_dir, channel, window):
    files = sorted(f for f in os.listdir(data_dir)
                   if os.path.isfile(os.path.join(data_dir, f)) and not f.startswith("."))
    if not files:
        sys.exit(f"No files found in {data_dir}")
    rows, skipped = [], []
    for file_idx, name in enumerate(files):
        path = os.path.join(data_dir, name)
        try:
            arr = pd.read_csv(path, sep=r"\s+", header=None, engine="python").to_numpy(dtype=float)
            sig = arr[:, channel]
        except Exception as exc:  # log, never silently drop
            skipped.append((name, str(exc)))
            continue
        n_win = len(sig) // window
        for w in range(n_win):
            feats = extract_features(sig[w * window:(w + 1) * window])
            feats.update({"file": name, "file_idx": file_idx, "window": w})
            rows.append(feats)
    return pd.DataFrame(rows), files, skipped


def assign_labels(df, n_files, healthy_frac, faulty_frac):
    h_end = int(np.floor(n_files * healthy_frac))
    f_start = int(np.ceil(n_files * (1 - faulty_frac)))
    lab = np.full(len(df), "Excluded", dtype=object)
    lab[df["file_idx"].to_numpy() < h_end] = "Healthy"
    lab[df["file_idx"].to_numpy() >= f_start] = "Faulty"
    df = df.copy()
    df["label"] = lab
    return df, h_end, f_start


def chronological_file_split(df, test_frac=0.20):
    """Inside each class, earliest files -> train, latest files -> test."""
    train_idx, test_idx = [], []
    for cls in ["Healthy", "Faulty"]:
        sub = df[df["label"] == cls]
        file_ids = np.sort(sub["file_idx"].unique())
        cut = int(np.floor(len(file_ids) * (1 - test_frac)))
        train_files = set(file_ids[:cut])
        train_idx += list(sub.index[sub["file_idx"].isin(train_files)])
        test_idx += list(sub.index[~sub["file_idx"].isin(train_files)])
    return df.loc[train_idx], df.loc[test_idx]


def metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_faulty": precision_score(y_true, y_pred, pos_label="Faulty", zero_division=0),
        "recall_faulty": recall_score(y_true, y_pred, pos_label="Faulty", zero_division=0),
        "f1_faulty": f1_score(y_true, y_pred, pos_label="Faulty", zero_division=0),
        "confusion_matrix_[Healthy,Faulty]": confusion_matrix(
            y_true, y_pred, labels=["Healthy", "Faulty"]).tolist(),
        "report": classification_report(y_true, y_pred, zero_division=0, output_dict=True),
    }


def get_models():
    return {
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED,
                                                class_weight="balanced", n_jobs=-1),
        "Decision Tree (baseline)": DecisionTreeClassifier(max_depth=5, random_state=SEED,
                                                           class_weight="balanced"),
        "Logistic Regression (baseline)": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
    }


def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Healthy", "Faulty"])
    ax.set_yticks([0, 1], ["Healthy", "Faulty"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=10)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                    color="white" if cm[i][j] > np.max(cm) / 2 else "black", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="folder with the IMS snapshot files (e.g. 2nd_test)")
    ap.add_argument("--channel", type=int, default=0, help="column index of the bearing channel")
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--healthy_frac", type=float, default=0.50)
    ap.add_argument("--faulty_frac", type=float, default=0.10)
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print("Extracting features ...")
    df, files, skipped = build_feature_table(args.data_dir, args.channel, args.window)
    df, h_end, f_start = assign_labels(df, len(files), args.healthy_frac, args.faulty_frac)
    df.to_csv(os.path.join(args.out_dir, "features.csv"), index=False)

    # RMS trend over time (supports the labelling rule)
    per_file = df.groupby("file_idx")["rms"].mean()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(per_file.index, per_file.values, lw=1, color="#1f4e79")
    ax.axvline(h_end, color="green", ls="--", lw=1, label="end of Healthy zone")
    ax.axvline(f_start, color="red", ls="--", lw=1, label="start of Faulty zone")
    ax.set_xlabel("Snapshot (file) number, chronological")
    ax.set_ylabel("Mean RMS per file")
    ax.set_title("RMS trend across the run-to-failure test", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "rms_trend.png"), dpi=200)
    plt.close(fig)

    lab = df[df["label"] != "Excluded"].copy()
    lab = lab.dropna(subset=FEATURES)
    counts_rows = lab["label"].value_counts().to_dict()
    counts_files = lab.groupby("label")["file_idx"].nunique().to_dict()

    fig, ax = plt.subplots(figsize=(4, 3.4))
    ax.bar(["Healthy", "Faulty"], [counts_rows.get("Healthy", 0), counts_rows.get("Faulty", 0)],
           color=["#2e7d32", "#c62828"])
    ax.set_ylabel("Number of feature rows (windows)")
    ax.set_title("Class distribution", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "class_distribution.png"), dpi=200)
    plt.close(fig)

    results = {
        "config": {
            "data_dir": args.data_dir, "channel": args.channel, "window_samples": args.window,
            "healthy_frac": args.healthy_frac, "faulty_frac": args.faulty_frac,
            "seed": SEED, "bins_for_entropy": 32,
        },
        "dataset": {
            "files_found": len(files), "files_skipped": skipped,
            "healthy_files_end_index": int(h_end), "faulty_files_start_index": int(f_start),
            "feature_rows_total": int(len(df)), "feature_rows_labelled": int(len(lab)),
            "rows_per_class": counts_rows, "files_per_class": counts_files,
        },
        "split_A_random_row_80_20": {}, "split_B_chronological_file_80_20": {},
    }

    # Split A: random, stratified (the 80:20 split of the intermediate report)
    Xa_tr, Xa_te, ya_tr, ya_te = train_test_split(
        lab[FEATURES], lab["label"], test_size=0.20, random_state=SEED, stratify=lab["label"])
    # Split B: chronological, file-wise (no shared files, test is later in time)
    tr_b, te_b = chronological_file_split(lab, 0.20)
    results["dataset"]["split_B_train_rows"] = int(len(tr_b))
    results["dataset"]["split_B_test_rows"] = int(len(te_b))
    results["dataset"]["split_A_train_rows"] = int(len(Xa_tr))
    results["dataset"]["split_A_test_rows"] = int(len(Xa_te))

    for name, model in get_models().items():
        model.fit(Xa_tr, ya_tr)
        results["split_A_random_row_80_20"][name] = metrics(ya_te, model.predict(Xa_te))
        model_b = get_models()[name]
        model_b.fit(tr_b[FEATURES], tr_b["label"])
        pred_b = model_b.predict(te_b[FEATURES])
        results["split_B_chronological_file_80_20"][name] = metrics(te_b["label"], pred_b)
        if name == "Random Forest":
            plot_confusion(results["split_A_random_row_80_20"][name]["confusion_matrix_[Healthy,Faulty]"],
                           "RF - split A (random 80:20)", os.path.join(args.out_dir, "confusion_A_random.png"))
            plot_confusion(results["split_B_chronological_file_80_20"][name]["confusion_matrix_[Healthy,Faulty]"],
                           "RF - split B (chronological)", os.path.join(args.out_dir, "confusion_B_chronological.png"))
            imp = pd.Series(model_b.feature_importances_, index=FEATURES).sort_values()
            results["rf_feature_importance_split_B"] = imp.sort_values(ascending=False).round(4).to_dict()
            results["rf_hyperparameters"] = {k: str(v) for k, v in model_b.get_params().items()
                                             if k in ("n_estimators", "max_depth", "min_samples_leaf",
                                                      "class_weight", "random_state", "max_features")}
            fig, ax = plt.subplots(figsize=(5.4, 3.6))
            ax.barh(imp.index, imp.values, color="#1f4e79")
            ax.set_xlabel("Importance (mean decrease in impurity)")
            ax.set_title("Random Forest feature importance (split B model)", fontsize=10)
            fig.tight_layout()
            fig.savefig(os.path.join(args.out_dir, "feature_importance.png"), dpi=200)
            plt.close(fig)

    with open(os.path.join(args.out_dir, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2, default=float)

    # Console summary to copy into Chapter 6
    print("\n=== DATASET ===")
    print(json.dumps(results["dataset"], indent=2, default=float))
    for key in ["split_A_random_row_80_20", "split_B_chronological_file_80_20"]:
        print(f"\n=== {key} ===")
        for name, m in results[key].items():
            cm = m["confusion_matrix_[Healthy,Faulty]"]
            print(f"{name:34s} acc={m['accuracy']:.4f} prec(F)={m['precision_faulty']:.4f} "
                  f"rec(F)={m['recall_faulty']:.4f} f1(F)={m['f1_faulty']:.4f}  CM={cm}")
    print("\nRF hyperparameters:", results["rf_hyperparameters"])
    print("RF feature importance:", results["rf_feature_importance_split_B"])
    print(f"\nAll outputs saved in ./{args.out_dir}/")


if __name__ == "__main__":
    main()
