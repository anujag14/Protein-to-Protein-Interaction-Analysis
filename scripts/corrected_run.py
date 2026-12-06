"""
Corrected version of the dissertation pipeline (same 100k-interaction network, same split settings),
fixing three issues found when reproducing Table 1:
  1. Centrality features are actually computed and stored (ppi_1.py never stored them -> all 0).
  2. Only proteins that have a UniProt annotation are classified. Unannotated proteins can never
     match a cancer keyword, so in the original run "Protein_Length == 0" meant "always normal" -
     a label shortcut, not biology.
  3. Cancer-neighbour ratio uses TRAINING labels only (the original used every label, incl. test).
  Also: DNA_Binding now reads UniProt's 'DNA_BIND' annotation (the original compared to 'Yes').

Usage: python corrected_run.py <sample_csv_gz> <protein.parquet|xlsx> <out_dir>
"""
import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, auc, confusion_matrix, f1_score, mean_squared_error,
                             precision_score, recall_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

sample_path, protein_path, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)
KW = ['p53', 'cell cycle', 'apoptosis', 'dna repair', 'tumor', 'oncogene', 'proliferation', 'metastasis',
      'cancer', 'mapk', 'pi3k', 'akt', 'wnt', 'tp53', 'brca', 'oncology', 'carcinoma', 'neoplasm',
      'malignant', 'mutation', 'growth factor', 'kinase', 'transcription factor', 'cell division',
      'angiogenesis']
rng = np.random.default_rng(42)

ppi = pd.read_csv(sample_path, index_col=0)
prot = pd.read_parquet(protein_path) if protein_path.suffix == ".parquet" else pd.read_excel(protein_path)
G = nx.Graph()
G.add_edges_from(zip(ppi["Protein A"], ppi["Protein B"]))
G.remove_edges_from(nx.selfloop_edges(G))
ann = prot[prot["Entry"].isin(set(G))].drop_duplicates("Entry", keep="last").set_index("Entry")
print(f"Network {G.number_of_nodes():,} nodes / {G.number_of_edges():,} edges; annotated {len(ann):,}")

t = time.time()
deg_c = nx.degree_centrality(G)
btw = nx.betweenness_centrality(G, k=500, seed=42)
# closeness estimated from 500 BFS sources (unbiased for mean distance; exact on 23k nodes is too slow)
nodes = list(G)
src = rng.choice(len(nodes), 500, replace=False)
dist_sum = dict.fromkeys(nodes, 0.0); reach = dict.fromkeys(nodes, 0)
for i in src:
    for n, dd in nx.single_source_shortest_path_length(G, nodes[i]).items():
        if dd > 0:
            dist_sum[n] += dd; reach[n] += 1
N = len(nodes)
clo = {n: ((reach[n] / 500) * (reach[n] / dist_sum[n]) if dist_sum[n] > 0 else 0.0) for n in nodes}  # WF-scaled
try:
    eig = nx.eigenvector_centrality(G, max_iter=500, tol=1e-6)
except nx.PowerIterationFailedConvergence:
    eig = nx.pagerank(G)
clu = nx.clustering(G)
print(f"Centralities computed in {time.time()-t:.0f}s")

df = pd.DataFrame({"Protein": list(ann.index)})
txt = (ann["Pathway"].fillna("") + " " + ann["Gene Ontology (biological process)"].fillna("") + " " +
       ann["Protein names"].fillna("") + " " + ann["Gene Names"].fillna("")).str.lower()
df["label"] = df.Protein.map(txt.apply(lambda s: int(any(k in s for k in KW))))
for name, d in [("Degree_Centrality", deg_c), ("Betweenness_Centrality", btw), ("Closeness_Centrality", clo),
                ("Eigenvector_Centrality", eig), ("Clustering_Coefficient", clu)]:
    df[name] = df.Protein.map(d)
df["Degree"] = df.Protein.map(dict(G.degree()))
df["Protein_Length"] = df.Protein.map(ann["Length"]).astype(float)
df["DNA_Binding"] = df.Protein.map(ann["DNA binding"].notna().astype(int))
print(f"Classified proteins: {len(df):,}  cancer share {df.label.mean():.1%}")

itr, ite = train_test_split(np.arange(len(df)), test_size=0.3, random_state=42, stratify=df.label)
train_lab = dict(zip(df.Protein.iloc[itr], df.label.iloc[itr]))
def ratio(n):
    v = [train_lab[m] for m in G.neighbors(n) if m in train_lab and m != n]
    return float(np.mean(v)) if v else 0.0
df["Cancer_Neighbor_Ratio"] = df.Protein.map(ratio)
FEATS = ['Degree_Centrality', 'Betweenness_Centrality', 'Closeness_Centrality', 'Eigenvector_Centrality',
         'Clustering_Coefficient', 'Degree', 'Protein_Length', 'DNA_Binding', 'Cancer_Neighbor_Ratio']
X, y = df[FEATS].values, df.label.values
Xtr, Xte, ytr, yte = X[itr], X[ite], y[itr], y[ite]

sc = lambda m: make_pipeline(StandardScaler(), m)
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": sc(SVC(probability=True, random_state=42)),
    "Logistic Regression": sc(LogisticRegression(random_state=42, max_iter=1000)),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42,
                             eval_metric="logloss"),
}
rows, curves, cms = [], {}, {}
for name, m in models.items():
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]; yp = (p >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(yte, p)
    rows.append({"Model": name, "Accuracy": accuracy_score(yte, yp), "Precision": precision_score(yte, yp),
                 "Recall": recall_score(yte, yp), "F1-score": f1_score(yte, yp),
                 "RMSE": float(np.sqrt(mean_squared_error(yte, yp))), "ROC-AUC": auc(fpr, tpr)})
    step = max(1, len(fpr) // 300)
    curves[name] = {"fpr": fpr[::step].round(4).tolist() + [1.0], "tpr": tpr[::step].round(4).tolist() + [1.0]}
    cms[name] = confusion_matrix(yte, yp).tolist()
pd.Series(models["Random Forest"].feature_importances_, index=FEATS, name="importance").round(5) \
    .to_csv(out_dir / "rf_importance.csv")
res = pd.DataFrame(rows)
print(res.round(4).to_string(index=False))
res.round(4).to_csv(out_dir / "results.csv", index=False)
(out_dir / "curves.json").write_text(json.dumps({"roc": curves, "cm": cms}))
sv = shap.TreeExplainer(models["XGBoost"]).shap_values(Xte)
out = pd.DataFrame(sv, columns=FEATS).round(5)
for j, f in enumerate(FEATS):
    out[f"val_{f}"] = Xte[:, j]
out["label"] = yte
out.to_csv(out_dir / "xgb_shap_test.csv.gz", index=False)
print(pd.Series(np.abs(sv).mean(0), index=FEATS).sort_values(ascending=False).round(4).to_string())
(out_dir / "meta.json").write_text(json.dumps({
    "nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "classified": len(df),
    "cancer_share": round(float(df.label.mean()), 4), "train": len(itr), "test": len(ite)}, indent=2))
