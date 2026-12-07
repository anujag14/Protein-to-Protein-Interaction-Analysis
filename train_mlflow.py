"""
train_mlflow.py
---------------
Wraps the existing XGBoost cancer-protein training pipeline with MLflow
experiment tracking. Logs parameters, metrics, the trained model artifact,
and a feature-importance plot so every run is fully reproducible.

Usage:
    python train_mlflow.py \
        --pairs data/PPI_sample100k_seed42.csv.gz \
        --proteins protein_dataset/protein.xlsx \
        --experiment "cancer-protein-classifier"
"""

import argparse
import json
import os
import warnings
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import networkx as nx
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ── Feature engineering ───────────────────────────────────────────────────────


def build_network_features(pairs_path: str, proteins_path: str) -> pd.DataFrame:
    """Build graph features from PPI pairs + UniProt protein annotations."""
    print("Loading interaction pairs...")
    pairs = pd.read_csv(
        pairs_path, compression="gzip" if pairs_path.endswith(".gz") else None
    )
    pairs.columns = pairs.columns.str.lower()

    # Build NetworkX graph
    G = nx.from_pandas_edgelist(pairs, source=pairs.columns[0], target=pairs.columns[1])
    print(f"Network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # Compute centrality features
    print("Computing centrality features (this takes ~2 min)...")
    degree = dict(G.degree())
    betweenness = nx.betweenness_centrality(G, normalized=True, seed=42)
    closeness = nx.closeness_centrality(G)
    eigenvector = nx.eigenvector_centrality(G, max_iter=500)
    clustering = nx.clustering(G)

    # Louvain community detection
    try:
        from community import best_partition

        communities = best_partition(G, random_state=42)
    except ImportError:
        communities = {n: 0 for n in G.nodes()}

    nodes_df = pd.DataFrame(
        {
            "protein_id": list(degree.keys()),
            "degree": list(degree.values()),
            "betweenness": [betweenness[n] for n in degree],
            "closeness": [closeness[n] for n in degree],
            "eigenvector": [eigenvector[n] for n in degree],
            "clustering_coef": [clustering[n] for n in degree],
            "community": [communities[n] for n in degree],
        }
    )

    # Load protein annotations
    print("Loading protein annotations...")
    proteins = pd.read_excel(proteins_path)
    proteins.columns = proteins.columns.str.lower().str.replace(" ", "_")
    id_col = [c for c in proteins.columns if "entry" in c or "id" in c][0]
    proteins = proteins.rename(columns={id_col: "protein_id"})

    # Cancer label: keyword match on pathway / function / name columns
    text_cols = [
        c
        for c in proteins.columns
        if any(k in c for k in ["pathway", "function", "name", "process", "gene"])
    ]
    combined_text = (
        proteins[text_cols]
        .fillna("")
        .astype(str)
        .apply(lambda row: " ".join(row).lower(), axis=1)
    )
    CANCER_KEYWORDS = [
        "cancer",
        "tumor",
        "tumour",
        "oncogen",
        "carcinoma",
        "p53",
        "apoptosis",
        "cell_cycle",
        "brca",
        "mapk",
        "pi3k",
        "wnt",
        "dna_repair",
        "kinase",
        "leukemia",
    ]
    proteins["cancer_label"] = combined_text.apply(
        lambda t: int(any(k in t for k in CANCER_KEYWORDS))
    )
    # Filter to Homo sapiens only
    if "organism" in proteins.columns:
        proteins = proteins[proteins["organism"].str.contains("Homo sapiens", na=False)]

    # Protein length feature
    if "length" in proteins.columns:
        proteins["protein_length"] = pd.to_numeric(
            proteins["length"], errors="coerce"
        ).fillna(0)
    else:
        proteins["protein_length"] = 0

    # Cancer-neighbour ratio (computed from training labels only — no leakage)
    df = nodes_df.merge(
        proteins[["protein_id", "cancer_label", "protein_length"]],
        on="protein_id",
        how="inner",
    )
    return df


def compute_cancer_neighbour_ratio(
    df: pd.DataFrame, G: nx.Graph, train_idx: np.ndarray
) -> np.ndarray:
    """
    Cancer-neighbour ratio computed from TRAINING proteins only,
    to avoid label leakage into the test set.
    """
    train_proteins = set(df.iloc[train_idx]["protein_id"])
    train_labels = dict(
        zip(df.iloc[train_idx]["protein_id"], df.iloc[train_idx]["cancer_label"])
    )
    ratios = []
    for pid in df["protein_id"]:
        neighbours = list(G.neighbors(pid)) if pid in G else []
        train_nbrs = [n for n in neighbours if n in train_proteins]
        if train_nbrs:
            ratios.append(np.mean([train_labels[n] for n in train_nbrs]))
        else:
            ratios.append(0.0)
    return np.array(ratios)


# ── Training ──────────────────────────────────────────────────────────────────

FEATURES = [
    "degree",
    "betweenness",
    "closeness",
    "eigenvector",
    "clustering_coef",
    "cancer_neighbour_ratio",
    "protein_length",
]


def train(
    pairs_path: str,
    proteins_path: str,
    experiment_name: str,
    n_estimators: int = 100,
    lr: float = 0.1,
    max_depth: int = 3,
    test_size: float = 0.3,
    seed: int = 42,
):

    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(
        run_name=f"xgboost_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    ):

        # ── Log parameters ────────────────────────────────────────────────────
        params = dict(
            n_estimators=n_estimators,
            learning_rate=lr,
            max_depth=max_depth,
            test_size=test_size,
            seed=seed,
            pairs_file=os.path.basename(pairs_path),
        )
        mlflow.log_params(params)
        print(f"MLflow run started. Params logged: {params}")

        # ── Build features ────────────────────────────────────────────────────
        df = build_network_features(pairs_path, proteins_path)
        print(
            f"Dataset: {len(df)} proteins, {df['cancer_label'].mean():.1%} cancer-labelled"
        )
        mlflow.log_metric("n_proteins", len(df))
        mlflow.log_metric("cancer_fraction", round(df["cancer_label"].mean(), 4))

        # ── Train / test split ────────────────────────────────────────────────
        X_raw = df[
            [
                "degree",
                "betweenness",
                "closeness",
                "eigenvector",
                "clustering_coef",
                "protein_length",
            ]
        ].values
        y = df["cancer_label"].values
        X_train_raw, X_test_raw, y_train, y_test, train_idx, test_idx = (
            train_test_split(
                X_raw,
                y,
                np.arange(len(df)),
                test_size=test_size,
                random_state=seed,
                stratify=y,
            )
        )

        # Cancer-neighbour ratio (leakage-free: computed from training labels only)
        # Rebuild G for ratio calculation
        pairs = pd.read_csv(
            pairs_path, compression="gzip" if pairs_path.endswith(".gz") else None
        )
        pairs.columns = pairs.columns.str.lower()
        G = nx.from_pandas_edgelist(
            pairs, source=pairs.columns[0], target=pairs.columns[1]
        )
        cnr = compute_cancer_neighbour_ratio(df, G, train_idx)
        X_full = np.column_stack([X_raw, cnr])

        X_train = X_full[train_idx]
        X_test = X_full[test_idx]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # ── Train XGBoost ─────────────────────────────────────────────────────
        model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            learning_rate=lr,
            max_depth=max_depth,
            random_state=seed,
            eval_metric="logloss",
            use_label_encoder=False,
        )
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

        # ── Evaluate ──────────────────────────────────────────────────────────
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = dict(
            accuracy=round(accuracy_score(y_test, y_pred), 4),
            precision=round(precision_score(y_test, y_pred), 4),
            recall=round(recall_score(y_test, y_pred), 4),
            f1=round(f1_score(y_test, y_pred), 4),
            roc_auc=round(roc_auc_score(y_test, y_proba), 4),
        )
        mlflow.log_metrics(metrics)
        print("\n── Results ──────────────────────")
        for k, v in metrics.items():
            print(f"  {k:12s}: {v}")

        # 5-fold cross-validation AUC
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
        mlflow.log_metric("cv_auc_mean", round(cv_scores.mean(), 4))
        mlflow.log_metric("cv_auc_std", round(cv_scores.std(), 4))
        print(f"\n  CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        # ── SHAP values ───────────────────────────────────────────────────────
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test[:200])

        fig, ax = plt.subplots(figsize=(8, 4))
        shap.summary_plot(
            shap_values,
            X_test[:200],
            feature_names=FEATURES,
            show=False,
            plot_type="bar",
        )
        plt.tight_layout()
        mlflow.log_figure(fig, "shap_feature_importance.png")
        plt.close()

        # ── Log classification report as artifact ─────────────────────────────
        report = classification_report(
            y_test, y_pred, target_names=["Normal", "Cancer"]
        )
        with open("/tmp/classification_report.txt", "w") as f:
            f.write(report)
        mlflow.log_artifact("/tmp/classification_report.txt")

        # ── Log model + scaler ────────────────────────────────────────────────
        mlflow.xgboost.log_model(
            model, "xgboost_model", registered_model_name="CancerProteinXGBoost"
        )
        joblib.dump(scaler, "/tmp/scaler.pkl")
        mlflow.log_artifact("/tmp/scaler.pkl")

        # Save model metadata for the API
        meta = {
            "features": FEATURES,
            "metrics": metrics,
            "run_id": mlflow.active_run().info.run_id,
        }
        with open("/tmp/model_meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        mlflow.log_artifact("/tmp/model_meta.json")

        print(f"\n✅ Run complete. MLflow run ID: {mlflow.active_run().info.run_id}")
        print("   View UI: mlflow ui   →  http://localhost:5000")

        return model, scaler, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True, help="PPI pairs CSV/GZ")
    parser.add_argument("--proteins", required=True, help="UniProt protein XLSX")
    parser.add_argument("--experiment", default="cancer-protein-classifier")
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--max_depth", type=int, default=3)
    args = parser.parse_args()

    train(
        pairs_path=args.pairs,
        proteins_path=args.proteins,
        experiment_name=args.experiment,
        n_estimators=args.n_estimators,
        lr=args.lr,
        max_depth=args.max_depth,
    )
