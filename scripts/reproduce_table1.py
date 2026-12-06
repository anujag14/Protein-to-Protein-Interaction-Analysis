"""
Faithful re-run of the dissertation pipeline in codes/ppi_1.py (main()):
  PPI (1,048,575 rows) -> sample(n=100_000, random_state=42) -> NetworkX graph
  -> UniProt attributes -> keyword cancer labels -> features -> StandardScaler
  -> 70/30 stratified split (random_state=42) -> RF, SVM, LR, Gradient Boosting (+ XGBoost).

Usage: python reproduce_table1.py <sample_csv_gz> <protein.parquet|xlsx> <out_dir> [--intended]
  --intended : compute the centrality features as intended (ppi_1.py's calculate_network_metrics
               never stores them, so in the original run they were all 0).
"""
import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, auc, confusion_matrix, f1_score, mean_squared_error,
                             precision_score, recall_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

sample_path, protein_path, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
INTENDED = "--intended" in sys.argv
out_dir.mkdir(parents=True, exist_ok=True)

# ppi_1.py _identify_cancer_proteins keyword list (25 keywords)
KW = ['p53', 'cell cycle', 'apoptosis', 'dna repair', 'tumor', 'oncogene', 'proliferation', 'metastasis',
      'cancer', 'mapk', 'pi3k', 'akt', 'wnt', 'tp53', 'brca', 'oncology', 'carcinoma', 'neoplasm',
      'malignant', 'mutation', 'growth factor', 'kinase', 'transcription factor', 'cell division',
      'angiogenesis']

t0 = time.time()
ppi = pd.read_csv(sample_path, index_col=0)
prot = pd.read_parquet(protein_path) if protein_path.suffix == ".parquet" else pd.read_excel(protein_path)

# --- create_network ---
G = nx.Graph()
w = ppi["Interaction Score"].fillna(0.5).astype(float)
G.add_edges_from((a, b, {"weight": x}) for a, b, x in zip(ppi["Protein A"], ppi["Protein B"], w))
nodes_in = set(G.nodes())
cols = ["Pathway", "Gene Ontology (biological process)", "Protein names", "Gene Names", "Length", "DNA binding"]
for row in prot[prot["Entry"].isin(nodes_in)][["Entry"] + cols].itertuples(index=False):
    attrs = {c: ("" if pd.isna(v) else v) for c, v in zip(cols, row[1:])}
    G.nodes[row[0]].update(attrs)
print(f"Network: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges ({time.time()-t0:.0f}s)")

# --- _identify_cancer_proteins ---
lab = {}
for n, d in G.nodes(data=True):
    text = " ".join(str(d.get(c, "")) for c in cols[:4]).lower()
    lab[n] = int(any(k in text for k in KW))
print(f"Cancer: {sum(lab.values()):,}  Normal: {len(lab)-sum(lab.values()):,}")

# --- metrics ---
zeros = {n: 0.0 for n in G}
if INTENDED:
    deg_c = nx.degree_centrality(G)
    btw = nx.betweenness_centrality(G, k=200, seed=42)
    clo = nx.closeness_centrality(G) if G.number_of_nodes() < 30000 else zeros
    try:
        eig = nx.eigenvector_centrality(G, max_iter=500, tol=1e-4)
    except Exception:
        eig = nx.pagerank(G, max_iter=500, tol=1e-4)
    clu = nx.clustering(G)
else:
    deg_c = btw = clo = eig = clu = zeros   # as in the original run (attributes never set)

# --- extract_features ---
X, y, names = [], [], []
for n in G.nodes():
    d = G.nodes[n]
    length = d.get("Length", 0)
    length = 0 if length == "" else length
    dna = 1 if d.get("DNA binding", "") == "Yes" else 0
    nb = list(G.neighbors(n))
    ratio = sum(lab.get(m, 0) for m in nb) / len(nb) if nb else 0
    X.append([deg_c[n], btw[n], clo[n], eig[n], clu[n], G.degree[n], length, dna, ratio])
    y.append(lab[n]); names.append(n)
X, y = np.array(X, dtype=float), np.array(y)
FEATS = ['Degree_Centrality', 'Betweenness_Centrality', 'Closeness_Centrality', 'Eigenvector_Centrality',
         'Clustering_Coefficient', 'Degree', 'Protein_Length', 'DNA_Binding', 'Cancer_Neighbor_Ratio']

# --- MLPipeline.prepare_data ---
Xs = StandardScaler().fit_transform(X)
idx = np.arange(len(y))
Xtr, Xte, ytr, yte, itr, ite = train_test_split(Xs, y, idx, test_size=0.3, random_state=42, stratify=y)
print(f"Train {len(ytr):,}  Test {len(yte):,}")

models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(probability=True, random_state=42),
    "Logistic Regression": LogisticRegression(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42,
                             eval_metric="logloss"),
}
rows, curves, cms = [], {}, {}
for name, m in models.items():
    t = time.time()
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    yp = m.predict(Xte)
    fpr, tpr, _ = roc_curve(yte, p)
    rows.append({"Model": name, "Accuracy": accuracy_score(yte, yp), "Precision": precision_score(yte, yp),
                 "Recall": recall_score(yte, yp), "F1-score": f1_score(yte, yp),
                 "RMSE": float(np.sqrt(mean_squared_error(yte, yp))), "ROC-AUC": auc(fpr, tpr)})
    step = max(1, len(fpr) // 300)
    curves[name] = {"fpr": fpr[::step].round(4).tolist() + [1.0], "tpr": tpr[::step].round(4).tolist() + [1.0]}
    cms[name] = confusion_matrix(yte, yp).tolist()
    print(f"{name:20s} acc {rows[-1]['Accuracy']:.4f} F1 {rows[-1]['F1-score']:.4f} "
          f"AUC {rows[-1]['ROC-AUC']:.4f}  cm {cms[name]}  ({time.time()-t:.0f}s)")

pd.Series(models["Random Forest"].feature_importances_, index=FEATS, name="importance").round(5) \
    .to_csv(out_dir / "rf_importance.csv")
res = pd.DataFrame(rows)
res.round(4).to_csv(out_dir / "results.csv", index=False)
(out_dir / "curves.json").write_text(json.dumps({"roc": curves, "cm": cms}))

# SHAP for XGBoost on the test set (unscaled feature values kept for colouring)
import shap
xgb = models["XGBoost"]
sv = shap.TreeExplainer(xgb).shap_values(Xte)
pd.DataFrame(sv, columns=FEATS).round(5).assign(**{f"val_{f}": X[ite][:, j] for j, f in enumerate(FEATS)},
                                                 label=yte).to_csv(out_dir / "xgb_shap_test.csv.gz", index=False)
meta = {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "cancer": int(sum(lab.values())),
        "train": int(len(ytr)), "test": int(len(yte)), "intended_centralities": INTENDED}
(out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
print(res.round(4).to_string(index=False))
