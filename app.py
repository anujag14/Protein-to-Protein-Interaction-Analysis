"""
🧬 Cancer Protein Detection from PPI Network Topology: Streamlit app
Author: Anuja Gaikwad · MSc Data Science (Distinction), Coventry University

Reads the pre-computed network files in app_data/ (built by prepare_data.py from
the UniProt annotations in protein_dataset.zip) and trains the classifiers live.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
from scipy.stats import mannwhitneyu
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, auc, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "app_data"
IMAGES = ROOT / "images"

st.set_page_config(page_title="Cancer Protein Detection · PPI Network ML",
                   page_icon="🧬", layout="wide", initial_sidebar_state="expanded")

# ─────────────────────────────── Theme ───────────────────────────────
NAVY, NAVY2, ACCENT = "#0B1F3A", "#16365F", "#E63946"
CANCER, NORMAL = "#E63946", "#3A86FF"
PALETTE = [CANCER, NORMAL, "#2A9D8F", "#F4A261", "#8E7DBE", "#264653", "#E9C46A", "#6C757D"]

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
.block-container {{ padding-top: 1.4rem; }}
.hero {{
  background: linear-gradient(-45deg, {NAVY}, {NAVY2}, #1D4E89, #0F2A4A);
  background-size: 400% 400%; animation: grad 14s ease infinite;
  border-radius: 18px; padding: 2.2rem 2.4rem 1.8rem; color: #fff; margin-bottom: 1.2rem;
  box-shadow: 0 10px 30px rgba(11,31,58,.25); position: relative; overflow: hidden;
}}
.hero:after {{ content:""; position:absolute; right:-80px; top:-80px; width:280px; height:280px;
  border-radius:50%; background: radial-gradient(circle, rgba(230,57,70,.35), transparent 70%);
  animation: pulse 6s ease-in-out infinite; }}
@keyframes grad {{ 0%{{background-position:0% 50%}} 50%{{background-position:100% 50%}} 100%{{background-position:0% 50%}} }}
@keyframes pulse {{ 0%,100%{{transform:scale(1);opacity:.8}} 50%{{transform:scale(1.15);opacity:1}} }}
@keyframes fadeUp {{ from{{opacity:0;transform:translateY(12px)}} to{{opacity:1;transform:none}} }}
.hero h1 {{ font-size: 2.1rem; font-weight: 800; margin: 0 0 .4rem; color:#fff; animation: fadeUp .8s ease both; }}
.hero p {{ font-size: 1.02rem; opacity: .88; margin: 0; max-width: 900px; animation: fadeUp 1.1s ease both; }}
.hero .tag {{ display:inline-block; background: rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.25);
  padding: .18rem .7rem; border-radius: 999px; font-size: .78rem; margin: .9rem .35rem 0 0; }}
.kpi {{ background:#fff; border-radius:14px; padding:1rem 1.1rem; border:1px solid #E6EAF0;
  border-top: 4px solid {NAVY2}; box-shadow: 0 2px 10px rgba(11,31,58,.06); height: 100%; }}
.kpi .v {{ font-size:1.7rem; font-weight:800; color:{NAVY}; line-height:1.1; }}
.kpi .l {{ font-size:.8rem; color:#5B6B7F; text-transform:uppercase; letter-spacing:.04em; }}
.kpi .s {{ font-size:.78rem; color:#8895A7; margin-top:.2rem; }}
.kpi.red {{ border-top-color:{ACCENT}; }}
.section {{ font-size:1.25rem; font-weight:800; color:{NAVY}; margin:1.2rem 0 .3rem;
  border-left:5px solid {ACCENT}; padding-left:.6rem; }}
.rq {{ background:#FFFFFF; border:1px solid #E1E7EF; border-left:6px solid {ACCENT}; border-radius:14px;
  padding:1.2rem 1.4rem; box-shadow:0 2px 12px rgba(11,31,58,.06); color:#1B2A41; }}
.rq-main {{ font-size:1.12rem; font-weight:600; line-height:1.55; color:{NAVY}; margin-bottom:1rem; }}
.rq-grid {{ display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:.75rem; }}
.rq-item {{ background:#F4F7FB; border-radius:10px; padding:.75rem .9rem; font-size:.93rem; line-height:1.5;
  color:#1B2A41; }}
.rq-tag {{ display:block; font-size:.74rem; font-weight:800; letter-spacing:.05em; text-transform:uppercase;
  color:{ACCENT}; margin-bottom:.25rem; }}
.rq-foot {{ margin-top:1rem; font-size:.88rem; line-height:1.55; color:#33445A; border-top:1px solid #E1E7EF;
  padding-top:.75rem; }}
.note {{ background:#F4F7FB; border-left:4px solid {NAVY2}; padding:.7rem 1rem; border-radius:8px;
  font-size:.9rem; color:#33445A; }}
.logos {{ margin:.9rem 0 .2rem; }} .logos span {{ display:inline-block; color:#fff; font-weight:700; font-size:.74rem;
  letter-spacing:.05em; text-transform:uppercase; padding:.32rem .7rem; border-radius:6px; margin:3px 6px 3px 0;
  box-shadow:0 2px 6px rgba(0,0,0,.12); }}
.pipe {{ display:flex; flex-wrap:wrap; gap:.5rem; align-items:center; }}
.pipe div {{ background:{NAVY}; color:#fff; padding:.45rem .8rem; border-radius:10px; font-size:.82rem; }}
.pipe span {{ color:{ACCENT}; font-weight:800; }}
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, {NAVY} 0%, {NAVY2} 100%); }}
[data-testid="stSidebar"] * {{ color: #E8EEF6 !important; }}
.stTabs [data-baseweb="tab"] {{ font-weight:600; }}
</style>
""", unsafe_allow_html=True)

FEATURES = ["Degree_Centrality", "Betweenness_Centrality", "Closeness_Centrality",
            "Eigenvector_Centrality", "Clustering_Coefficient", "Degree",
            "Protein_Length", "DNA_Binding", "Binding_Sites", "Cancer_Neighbor_Ratio"]
NICE = {f: f.replace("_", " ") for f in FEATURES}
TOPO = FEATURES[:6]


# ─────────────────────────────── Data & models ───────────────────────────────
@st.cache_data(show_spinner=False)
def load():
    nodes = pd.read_csv(DATA / "nodes.csv")
    nodes["Type"] = np.where(nodes.is_cancer == 1, "Cancer", "Normal")
    edges = pd.read_csv(DATA / "edges.csv")
    meta = json.loads((DATA / "meta.json").read_text())
    go_terms = pd.read_csv(DATA / "nlp_go_terms.csv")
    words = pd.read_csv(DATA / "nlp_words.csv")
    kw = pd.read_csv(DATA / "keyword_hits.csv")
    orgs = pd.read_csv(DATA / "organisms.csv")

    # Train/test split first, so the neighbour feature only ever sees TRAINING labels (no leakage)
    idx_tr, idx_te = train_test_split(np.arange(len(nodes)), test_size=0.3, random_state=42,
                                      stratify=nodes["is_cancer"])
    nodes["Split"] = "test"
    nodes.loc[idx_tr, "Split"] = "train"
    train_lab = dict(zip(nodes.Entry[idx_tr], nodes.is_cancer[idx_tr]))
    both = pd.concat([edges.rename(columns={"source": "a", "target": "b"}),
                      edges.rename(columns={"source": "b", "target": "a"})])
    both["lab"] = both["b"].map(train_lab)
    ratio = both.dropna(subset=["lab"]).groupby("a")["lab"].mean()
    nodes["Cancer_Neighbor_Ratio"] = nodes.Entry.map(ratio).fillna(0.0)
    return nodes, edges, meta, go_terms, words, kw, orgs


@st.cache_resource(show_spinner="Training XGBoost, Random Forest, SVM and Logistic Regression…")
def train(nodes: pd.DataFrame):
    X, y = nodes[FEATURES], nodes["is_cancer"]
    tr = nodes["Split"] == "train"
    Xtr, Xte, ytr, yte = X[tr], X[~tr], y[tr], y[~tr]
    models = {
        "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=3,
                                 eval_metric="logloss", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(probability=True, random_state=42)),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    }
    res = {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        yhat = (p >= 0.5).astype(int)
        fpr, tpr, _ = roc_curve(yte, p)
        res[name] = dict(model=m, proba=p, pred=yhat, fpr=fpr, tpr=tpr, auc=auc(fpr, tpr),
                         accuracy=accuracy_score(yte, yhat), precision=precision_score(yte, yhat),
                         recall=recall_score(yte, yhat), f1=f1_score(yte, yhat),
                         cm=confusion_matrix(yte, yhat))
    explainer = shap.TreeExplainer(models["XGBoost"])
    shap_vals = explainer.shap_values(X)
    return res, Xte, yte, explainer, shap_vals


@st.cache_data(show_spinner=False)
def load_runs():
    runs = {}
    for k in ["original", "corrected"]:
        d = DATA / f"run_{k}"
        cur = json.loads((d / "curves.json").read_text())
        sh = pd.read_csv(d / "xgb_shap_test.csv.gz")
        feats = [c for c in sh.columns if not c.startswith("val_") and c != "label"]
        runs[k] = {"res": pd.read_csv(d / "results.csv"), "cur": cur,
                   "meta": json.loads((d / "meta.json").read_text()),
                   "shap_imp": sh[feats].abs().mean().rename(index=lambda f: f.replace("_", " ")),
                   "unannotated_share": float((sh["val_Protein_Length"] == 0).mean()),
                   "shap": sh,
                   "rf_imp": pd.read_csv(d / "rf_importance.csv", index_col=0)["importance"]
                   .rename(index=lambda f: f.replace("_", " "))}
    return runs


nodes, edges, meta, go_terms, words, kw, orgs = load()
SUBGRAPHS = pd.read_csv(DATA / "subgraphs.csv")
RUNS = load_runs()
results, X_test, y_test, explainer, shap_vals = train(nodes)
xgb = results["XGBoost"]


def kpi(col, value, label, sub="", red=False):
    col.markdown(f'<div class="kpi {"red" if red else ""}"><div class="l">{label}</div>'
                 f'<div class="v">{value}</div><div class="s">{sub}</div></div>', unsafe_allow_html=True)


def style(fig, h=420):
    fig.update_layout(height=h, template="plotly_white", margin=dict(l=10, r=10, t=50, b=10),
                      font=dict(family="Inter, sans-serif", color="#22324A"),
                      title_font=dict(size=15, color=NAVY), legend_title_text="")
    return fig


# ─────────────────────────────── Sidebar ───────────────────────────────
with st.sidebar:
    st.markdown("## 🧬 PPI Cancer ML")
    st.markdown("**Anuja Gaikwad**  \nMSc Data Science, Distinction  \nCoventry University · 2024/25")
    st.markdown("---")
    st.markdown("**Network in this app**")
    st.caption(meta["network_source"])
    st.markdown(f"- {meta['sub_nodes']:,} proteins\n- {meta['sub_edges']:,} edges\n"
                f"- {meta['communities']} Louvain communities")
    st.markdown("---")
    st.markdown("📂 [GitHub repo](https://github.com/anujag14/Protein-to-Protein-Interaction-Analysis)  \n"
                "🔗 [LinkedIn](https://www.linkedin.com/in/anuja-gaikwad)  \n"
                "📄 [Dissertation PDF](https://github.com/anujag14/Protein-to-Protein-Interaction-Analysis/blob/main/Gaikwad_Anuja_15328559_2025.pdf)")

# ─────────────────────────────── Hero ───────────────────────────────
st.markdown(f"""
<div class="hero">
  <h1>🧬 Cancer Protein Detection from PPI Network Topology</h1>
  <p>Can a protein's <b>position</b> in the human interaction network (its degree, centrality and community)
  predict whether it is cancer-associated? Graph features + XGBoost + SHAP + NLP on UniProt annotations.</p>
  <span class="tag">NetworkX</span><span class="tag">XGBoost</span><span class="tag">SHAP</span>
  <span class="tag">Louvain communities</span><span class="tag">NLP · GO text mining</span>
  <span class="tag">MSc Dissertation · Distinction</span>
</div>
""", unsafe_allow_html=True)

c = st.columns(5)
kpi(c[0], "0.915", "XGBoost ROC-AUC", "original dissertation run, reproduced", red=True)
kpi(c[1], "0.63", "Corrected ROC-AUC", "leakage removed · topology signal", red=True)
kpi(c[2], f"{meta['sub_nodes']:,}", "Proteins (nodes)", f"top-2,000 by degree")
kpi(c[3], f"{meta['sub_edges']:,}", "Interactions (edges)", f"density {meta['density']:.4f}")
kpi(c[4], "5", "Classifiers compared", "XGBoost · GB · RF · SVM · LR")

LOGOS = [("🐍 Python", "#3776AB"), ("⚡ XGBoost", "#FF6600"), ("🔬 scikit-learn", "#F7931E"),
         ("🕸️ NetworkX", "#2C5BB4"), ("🔍 SHAP", "#9B59B6"), ("📈 Plotly", "#3F4F75"),
         ("🧬 UniProt", "#00A0B0"), ("🎈 Streamlit", "#FF4B4B")]
st.markdown('<div class="logos">' + "".join(f'<span style="background:{c}">{t}</span>' for t, c in LOGOS) + "</div>",
            unsafe_allow_html=True)

tabs = st.tabs(["📌 Overview", "🕸️ Network Explorer", "📊 Topology Analysis", "🤖 Model Performance",
                "🔍 SHAP Explainability", "🎯 Live Estimator", "📝 NLP Insights", "🖼️ Gallery"])

# ─────────────────────────────── Overview ───────────────────────────────
with tabs[0]:
    st.markdown('<div class="section">Research question</div>', unsafe_allow_html=True)
    st.markdown(f"""
<div class="rq">
  <div class="rq-main">
    Within the human protein-protein interaction network, do cancer-associated proteins occupy measurably
    different positions from other proteins, and can those positions (degree, betweenness, closeness and
    eigenvector centrality, clustering coefficient and community membership) be used by machine-learning
    models to identify which proteins are associated with cancer?
  </div>
  <div class="rq-grid">
    <div class="rq-item"><span class="rq-tag">RQ1 · Topology</span>
      Do cancer-associated proteins differ from other proteins in degree, centrality and clustering, and are
      they over-represented among the most connected hub proteins?</div>
    <div class="rq-item"><span class="rq-tag">RQ2 · Prediction</span>
      How well can Random Forest, SVM, Logistic Regression, Gradient Boosting and XGBoost classify cancer
      association on a held-out test set, measured by ROC-AUC, precision, recall and F1?</div>
    <div class="rq-item"><span class="rq-tag">RQ3 · Explanation</span>
      Which features drive the predictions according to SHAP, and do they agree with network-medicine theory
      that disease proteins cluster at hubs and bridges?</div>
    <div class="rq-item"><span class="rq-tag">RQ4 · Validity</span>
      How much of the predictive performance remains once annotation bias and label leakage are removed,
      and what does that reveal about the true signal in network position?</div>
  </div>
  <div class="rq-foot"><b>Hypothesis (H1):</b> cancer-associated proteins have higher centrality than other
    proteins, and centrality features improve classification over chance. <b>Null (H0):</b> network position
    carries no information about cancer association.<br>
    <b>Data:</b> {meta['full_edges']:,} human protein interactions (PPI_1.csv: BioGRID, IntAct, HPRD) and
    {meta['uniprot_rows']:,} UniProt annotations; cancer labels from a keyword rule on pathway, Gene Ontology,
    protein and gene names.</div>
</div>""", unsafe_allow_html=True)
    st.markdown('<div class="section">Pipeline</div>', unsafe_allow_html=True)
    st.markdown('<div class="pipe"><div>UniProt annotations</div><span>➜</span><div>Cancer labelling (keywords)</div>'
                '<span>➜</span><div>Network construction</div><span>➜</span><div>Top-2,000 subgraph</div>'
                '<span>➜</span><div>Centralities + Louvain</div><span>➜</span><div>RF · SVM · LR · GB · XGBoost</div>'
                '<span>➜</span><div>SHAP</div><span>➜</span><div>Disease modules</div></div>',
                unsafe_allow_html=True)

    l, r = st.columns([1.1, 1])
    with l:
        st.markdown('<div class="section">Key findings</div>', unsafe_allow_html=True)
        st.markdown("""
- **Original run reproduced exactly**: Table 1 recomputed to four decimals; XGBoost added on the same split
  scores best (ROC-AUC 0.915 vs Gradient Boosting 0.913).
- **Validation caught a shortcut**: SHAP showed the original models leaned on "is this protein annotated?",
  not on network position; centrality features had never been stored.
- **Corrected result**: with the shortcut removed and real centralities, topology gives a modest but genuine
  signal (ROC-AUC ≈ 0.63); degree and eigenvector centrality are the strongest predictors.
- **Hubs are enriched for cancer proteins**: the cancer share rises among the most-connected proteins.
- **Disease modules are detectable**: e.g. the TP53 · RB1 · E2F1 · CDK2/4 · CCND1 cell-cycle cluster.
- **"False positives" are interesting**: highly central metabolic hubs may be cancer *dependencies*.
""")
    with r:
        st.markdown('<div class="section">Class balance in this network</div>', unsafe_allow_html=True)
        vc = nodes["Type"].value_counts().reset_index()
        fig = px.pie(vc, names="Type", values="count", hole=.6, color="Type",
                     color_discrete_map={"Cancer": CANCER, "Normal": NORMAL})
        fig.update_traces(textinfo="percent+label")
        st.plotly_chart(style(fig, 300).update_layout(showlegend=False), width="stretch")
        st.caption(f"Across all {meta['human_proteins']:,} human UniProt proteins the keyword rule labels "
                   f"{meta['human_cancer_share']:.0%} as cancer-associated; the share rises in the top-degree "
                   "subgraph: the 'cancer proteins are hubs' effect.")

    with st.expander("ℹ️ About the data behind this app"):
        st.markdown(f"""
* **Annotations:** `protein.xlsx` (UniProt): {meta['uniprot_rows']:,} rows, filtered to
  **{meta['human_proteins']:,} *Homo sapiens*** proteins.
* **Network:** {meta['network_source']}, {meta['full_edges']:,} interactions → top-2,000 proteins by degree
  ({meta['sub_nodes']:,} nodes, {meta['sub_edges']:,} edges), exactly the dissertation's top-2000 network.
* **Labels:** the keyword rule from the project code (`p53`, `apoptosis`, `cell cycle`, `kinase`, `wnt`, …)
  applied to pathway, GO process, protein and gene names.
* **Cancer neighbour ratio:** share of a protein's partners that are cancer-labelled, as in the original
  `extract_features` code, but computed from **training-set labels only**, so test labels never leak in.
* **Split:** 70 / 30 stratified, `random_state=42`. XGBoost: 100 trees, learning rate 0.1, max depth 3.
* **Model Performance** reproduces dissertation Table 1 from the original code and adds XGBoost; the
  interactive SHAP and estimator views use an XGBoost trained on the top-2,000 network shown here.
""")

# ─────────────────────────────── Network explorer ───────────────────────────────
with tabs[1]:
    st.markdown('<div class="section">Interactive PPI network</div>', unsafe_allow_html=True)
    BLUE_N, RED_C = "#4472C4", "#FF4444"
    a, b, cc = st.columns([1.1, 1.3, 1.4])
    size = a.select_slider("Subgraph (top proteins by degree)", [100, 200, 500, 1000, 2000], value=2000)
    colour_by = b.radio("Colour nodes by", ["Cancer vs Normal (keyword rule)",
                                            "Cancer vs Normal ('cancer' text match, README figures)",
                                            "Louvain community"])
    search = cc.selectbox("Highlight a protein", ["(none)"] + sorted(nodes["Gene"].astype(str).unique().tolist()))

    sub = nodes.nlargest(size, "Degree").copy()
    xc, yc = ("x", "y") if size == 2000 else (f"x{size}", f"y{size}")
    sub["px"], sub["py"] = sub[xc], sub[yc]
    ids = set(sub.Entry)
    e = edges[edges.source.isin(ids) & edges.target.isin(ids)]
    pos = sub.set_index("Entry")[["px", "py"]]
    ex = np.column_stack([pos.loc[e.source, "px"].values, pos.loc[e.target, "px"].values,
                          np.full(len(e), np.nan)]).ravel()
    ey = np.column_stack([pos.loc[e.source, "py"].values, pos.loc[e.target, "py"].values,
                          np.full(len(e), np.nan)]).ravel()
    fig = go.Figure(go.Scattergl(x=ex, y=ey, mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(width=.35 if size >= 1000 else .6,
                                           color="rgba(110,110,110,.25)" if size >= 1000 else "rgba(110,110,110,.45)")))
    hover = ("<b>%{customdata[0]}</b><br>Type: %{customdata[1]}<br>Name: %{customdata[2]}<br>"
             "Gene: %{customdata[3]}<br>Pathway: %{customdata[4]}<br>Degree: %{customdata[5]}"
             "<br>Community: %{customdata[6]}<extra></extra>")
    sub["TypeShown"] = sub.Type
    if "text match" in colour_by:
        sub["TypeShown"] = np.where(sub.Cancer_Text_Match == 1, "Cancer", "Normal")
    sub["PathwayShown"] = sub.Pathway.fillna("").replace("", "n/a")
    cd_cols = ["Entry", "TypeShown", "Full_Name", "Gene", "PathwayShown", "Degree", "Community"]
    msize = {100: 13, 200: 12, 500: 10, 1000: 9, 2000: 9}[size]
    if colour_by.startswith("Cancer"):
        for t, col in [("Normal", BLUE_N), ("Cancer", RED_C)]:
            d = sub[sub.TypeShown == t]
            fig.add_trace(go.Scattergl(
                x=d.px, y=d.py, mode="markers", name=f"{t} ({len(d):,})", customdata=d[cd_cols],
                marker=dict(size=msize, color=col, line=dict(width=.6, color="rgba(255,255,255,.7)")),
                hovertemplate=hover, hoverlabel=dict(bgcolor=col, font=dict(color="white", size=12))))
    else:
        top_c = sub.Community.value_counts().index[:8]
        for i, cm in enumerate(top_c):
            d = sub[sub.Community == cm]
            col = PALETTE[i % len(PALETTE)]
            fig.add_trace(go.Scattergl(
                x=d.px, y=d.py, mode="markers", name=f"Community {cm} ({len(d)})", customdata=d[cd_cols],
                marker=dict(size=msize, color=col, line=dict(width=.6, color="white")),
                hovertemplate=hover, hoverlabel=dict(bgcolor=col, font=dict(color="white"))))
    if search != "(none)" and search in set(sub.Gene.astype(str)):
        hit = sub[sub.Gene.astype(str) == search].iloc[0]
        fig.add_trace(go.Scatter(x=[hit.px], y=[hit.py], mode="markers+text", text=[f"<b>{search}</b>"],
                                 textposition="top center", hoverinfo="skip", name="Selected",
                                 marker=dict(size=30, color="rgba(0,0,0,0)", line=dict(width=3, color="#FFB703"))))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.add_annotation(text=f"Nodes: {len(sub):,} | Edges: {len(e):,}", xref="paper", yref="paper", x=0, y=-0.02,
                       showarrow=False, font=dict(color="#6C757D", size=12))
    fig.update_layout(title=dict(text=f"Interactive PPI Network: Top {size}", x=.5, font=dict(size=20)),
                      legend=dict(orientation="h", y=1.02, x=1, xanchor="right"))
    st.plotly_chart(style(fig, 680), width="stretch")
    st.caption("Hover a node for its details, drag to zoom, double-click to reset. Built from every PPI_1.csv "
               "interaction between UniProt-annotated proteins, as in the dissertation's ppi_4.py "
               "(Top 2000 = 2,000 nodes, 96,732 edges).")
    if search != "(none)" and search not in set(sub.Gene.astype(str)):
        st.info(f"{search} is outside the top {size}. Choose a larger subgraph to see it.")

    if search != "(none)":
        hit = nodes[nodes.Gene.astype(str) == search].iloc[0]
        nb = pd.concat([edges[edges.source == hit.Entry].target, edges[edges.target == hit.Entry].source])
        nbd = nodes[nodes.Entry.isin(nb)]
        p = xgb["model"].predict_proba(hit[FEATURES].to_frame().T.astype(float))[0, 1]
        k = st.columns(5)
        kpi(k[0], search, "Protein", hit.Protein[:28])
        kpi(k[1], hit.Type, "Label", hit.Pathway[:40] if isinstance(hit.Pathway, str) else "", red=hit.Type == "Cancer")
        kpi(k[2], f"{p:.0%}", "XGBoost P(cancer)")
        kpi(k[3], int(hit.Degree), "Degree", f"rank #{int((nodes.Degree > hit.Degree).sum()) + 1}")
        kpi(k[4], f"{(nbd.is_cancer.mean() if len(nbd) else 0):.0%}", "Cancer neighbours", f"{len(nbd)} partners")

    st.markdown('<div class="section">Subgraph properties (dissertation Appendix C, Table 4: reproduced)</div>',
                unsafe_allow_html=True)
    l, r = st.columns([1.35, 1])
    l.dataframe(SUBGRAPHS, width="stretch", hide_index=True)
    sg = SUBGRAPHS.assign(**{"Keyword rule": 100 * SUBGRAPHS["Cancer (keyword rule)"] / SUBGRAPHS.Nodes,
                             "'cancer' text match": 100 * SUBGRAPHS["Cancer ('cancer' text match)"] / SUBGRAPHS.Nodes})
    fig = px.line(sg.melt(id_vars="Subgraph", value_vars=["Keyword rule", "'cancer' text match"],
                          var_name="Label rule", value_name="% cancer"),
                  x="Subgraph", y="% cancer", color="Label rule", markers=True,
                  color_discrete_sequence=[CANCER, NAVY], title="Cancer share as the subgraph grows")
    r.plotly_chart(style(fig, 330), width="stretch")
    st.caption("Node and edge counts match the dissertation exactly. The README network figures used the "
               "'cancer' text-match label (32 cancer proteins in the top 2,000); the models use the broader "
               "keyword rule from the classification code.")

    st.markdown('<div class="section">Louvain communities: disease-module enrichment</div>', unsafe_allow_html=True)
    comm = (nodes.groupby("Community")
            .agg(Proteins=("Entry", "size"), Cancer_share=("is_cancer", "mean"), Mean_degree=("Degree", "mean"),
                 Hubs=("Gene", lambda s: ", ".join(nodes.loc[s.index].nlargest(5, "Degree").Gene.astype(str))))
            .query("Proteins >= 10").sort_values("Proteins", ascending=False).reset_index())
    base = nodes.is_cancer.mean()
    fig = px.scatter(comm, x="Proteins", y="Cancer_share", size="Mean_degree", color="Cancer_share",
                     color_continuous_scale=[[0, NORMAL], [.5, "#F1F1F1"], [1, CANCER]], range_color=[0, 1],
                     hover_data=["Community", "Hubs"], title="Each bubble is a community (size = mean degree)")
    fig.add_hline(y=base, line_dash="dash", line_color=NAVY, annotation_text=f"network average {base:.0%}")
    fig.update_yaxes(tickformat=".0%", title="Share of cancer-labelled proteins")
    st.plotly_chart(style(fig, 420), width="stretch")
    st.dataframe(comm.assign(Cancer_share=lambda d: (d.Cancer_share * 100).round(1).astype(str) + "%",
                             Mean_degree=lambda d: d.Mean_degree.round(1)),
                 width="stretch", hide_index=True)

# ─────────────────────────────── Topology analysis ───────────────────────────────
with tabs[2]:
    st.markdown('<div class="section">Do cancer proteins occupy different network positions?</div>',
                unsafe_allow_html=True)
    rows = []
    for f in TOPO + ["Protein_Length", "Binding_Sites"]:
        ca, no = nodes.loc[nodes.is_cancer == 1, f], nodes.loc[nodes.is_cancer == 0, f]
        _, pval = mannwhitneyu(ca, no, alternative="two-sided")
        rows.append({"Feature": NICE[f], "Cancer median": ca.median(), "Normal median": no.median(),
                     "Cancer mean": ca.mean(), "Normal mean": no.mean(), "Ratio (mean)": ca.mean() / max(no.mean(), 1e-12),
                     "p-value": pval, "Significant (p<0.05)": "✅" if pval < .05 else "No"})
    stats_df = pd.DataFrame(rows)
    l, r = st.columns([1, 1.25])
    with l:
        fig = px.bar(stats_df, x="Ratio (mean)", y="Feature", orientation="h",
                     color=np.where(stats_df["Ratio (mean)"] >= 1, "Higher in cancer", "Higher in normal"),
                     color_discrete_map={"Higher in cancer": CANCER, "Higher in normal": NORMAL},
                     title="Cancer ÷ normal mean, per feature")
        fig.add_vline(x=1, line_dash="dash", line_color=NAVY)
        st.plotly_chart(style(fig, 400), width="stretch")
    with r:
        st.dataframe(stats_df.style.format({"Cancer median": "{:.4g}", "Normal median": "{:.4g}",
                                            "Cancer mean": "{:.4g}", "Normal mean": "{:.4g}",
                                            "Ratio (mean)": "{:.2f}", "p-value": "{:.2e}"}),
                     width="stretch", hide_index=True, height=330)
        st.caption("Mann-Whitney U test (centralities are heavily skewed, so a rank test is used).")

    f_sel = st.selectbox("Compare the distribution of", TOPO, index=2, format_func=lambda f: NICE[f])
    l, r = st.columns(2)
    fig = px.violin(nodes, x="Type", y=f_sel, color="Type", box=True, points=False,
                    color_discrete_map={"Cancer": CANCER, "Normal": NORMAL}, title=f"{NICE[f_sel]} by class")
    l.plotly_chart(style(fig, 400).update_layout(showlegend=False), width="stretch")
    dd = nodes.groupby(["Degree", "Type"]).size().reset_index(name="Proteins")
    fig = px.scatter(dd, x="Degree", y="Proteins", color="Type", log_x=True, log_y=True,
                     color_discrete_map={"Cancer": CANCER, "Normal": NORMAL},
                     title="Degree distribution (log-log): heavy-tailed, hub-dominated")
    r.plotly_chart(style(fig, 400), width="stretch")

    fig = px.scatter(nodes, x="Closeness_Centrality", y="Betweenness_Centrality", color="Type", size="Degree",
                     size_max=18, opacity=.7, hover_data=["Gene", "Protein"], log_y=True,
                     color_discrete_map={"Cancer": CANCER, "Normal": NORMAL},
                     title="Closeness vs betweenness centrality (bubble = degree)")
    st.plotly_chart(style(fig, 460), width="stretch")

    st.markdown('<div class="section">Top cancer and normal proteins by degree (as in dissertation Tables 2 & 3)</div>',
                unsafe_allow_html=True)
    tcols = ["Entry", "Gene", "Protein", "Degree", "Degree_Centrality", "Betweenness_Centrality",
             "Clustering_Coefficient", "Pathway"]
    fmt = {"Degree_Centrality": "{:.4f}", "Betweenness_Centrality": "{:.4f}", "Clustering_Coefficient": "{:.4f}"}
    l, r = st.columns(2)
    l.markdown("**🔴 Top 10 cancer proteins**")
    l.dataframe(nodes[nodes.is_cancer == 1].nlargest(10, "Degree")[tcols].style.format(fmt),
                width="stretch", hide_index=True)
    r.markdown("**🔵 Top 10 normal proteins**")
    r.dataframe(nodes[nodes.is_cancer == 0].nlargest(10, "Degree")[tcols].style.format(fmt),
                width="stretch", hide_index=True)
    top10 = nodes.nlargest(15, "Degree")
    fig = px.bar(top10.sort_values("Degree"), x="Degree", y="Gene", orientation="h", color="Type",
                 color_discrete_map={"Cancer": CANCER, "Normal": NORMAL}, hover_data=["Entry", "Protein"],
                 title="15 most connected proteins in the top-2,000 network")
    st.plotly_chart(style(fig, 430), width="stretch")

# ─────────────────────────────── Model performance ───────────────────────────────
with tabs[3]:
    MODEL_COLS = {"Random Forest": NAVY, "SVM": "#2A9D8F", "Logistic Regression": "#F4A261",
                  "Gradient Boosting": "#8E7DBE", "XGBoost": CANCER}

    def render_run(run, key, note):
        res, cur = run["res"], run["cur"]
        best = res.loc[res["ROC-AUC"].idxmax()]
        k = st.columns(4)
        kpi(k[0], f"{best['ROC-AUC']:.3f}", "Best ROC-AUC", best.Model, red=True)
        x = res.set_index("Model").loc["XGBoost"]
        kpi(k[1], f"{x['Accuracy']:.1%}", "XGBoost accuracy", f"precision {x['Precision']:.2f} · recall {x['Recall']:.2f}")
        kpi(k[2], f"{res['F1-score'].max():.3f}", "Best F1 (cancer)", res.loc[res['F1-score'].idxmax(), 'Model'])
        n_te = sum(map(sum, cur["cm"]["XGBoost"]))
        maj = max(sum(cur["cm"]["XGBoost"][0]), sum(cur["cm"]["XGBoost"][1])) / n_te
        kpi(k[3], f"{maj:.1%}", "Majority-class baseline", f"{n_te:,} test proteins")
        l, r = st.columns([1.15, 1])
        with l:
            st.dataframe(res.style.format({c: "{:.4f}" for c in res.columns if c != "Model"})
                         .highlight_max(subset=["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"],
                                        color="#FDE2E4").highlight_min(subset=["RMSE"], color="#FDE2E4"),
                         width="stretch", hide_index=True)
            long_ = res.drop(columns="RMSE").melt(id_vars="Model", var_name="Metric", value_name="Score")
            fig = px.bar(long_, x="Metric", y="Score", color="Model", barmode="group",
                         color_discrete_map=MODEL_COLS, title="Metrics by model")
            fig.update_yaxes(range=[0, 1])
            st.plotly_chart(style(fig, 340), width="stretch", key=f"bar_{key}")
        fig = go.Figure()
        for n, c in cur["roc"].items():
            a = float(res.set_index("Model").loc[n, "ROC-AUC"])
            fig.add_trace(go.Scatter(x=c["fpr"], y=c["tpr"], name=f"{n} (AUC {a:.3f})",
                                     line=dict(color=MODEL_COLS[n], width=3 if n == "XGBoost" else 2)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="#9AA5B1"), showlegend=False))
        fig.update_layout(title="ROC curves", xaxis_title="False positive rate", yaxis_title="True positive rate",
                          legend=dict(x=.38, y=.04))
        r.plotly_chart(style(fig, 520), width="stretch", key=f"roc_{key}")
        cols = st.columns(5)
        for col, (n, cm_) in zip(cols, cur["cm"].items()):
            (tn, fp), (fn, tp) = cm_
            fig = px.imshow(cm_, text_auto=True, x=["Pred N", "Pred C"], y=["True N", "True C"],
                            color_continuous_scale=[[0, "#EEF3F9"], [1, MODEL_COLS[n]]],
                            title=f"{n}<br><sup>acc {(tn + tp) / (tn + fp + fn + tp):.3f} · recall {tp / max(tp + fn, 1):.2f}</sup>")
            col.plotly_chart(style(fig, 260).update_coloraxes(showscale=False).update_layout(margin=dict(t=70)),
                             width="stretch", key=f"cm_{key}_{n}")
        st.caption(note)

    st.markdown('<div class="section">① Table 1: original dissertation run, reproduced, with XGBoost added</div>',
                unsafe_allow_html=True)
    om = RUNS["original"]["meta"]
    st.markdown(f"Re-running `ppi_1.py` on the project data (100,000 interactions sampled from PPI_1.csv with "
                f"`random_state=42` → {om['nodes']:,} proteins, {om['cancer']:,} cancer-labelled; 70/30 stratified "
                f"split) reproduces **Table 1 and Fig 5 of the dissertation exactly**: every metric to four decimals "
                f"and every confusion matrix. **XGBoost** (100 trees, learning rate 0.1, max depth 3, as in section 3.3) "
                f"was trained on the identical split.")
    render_run(RUNS["original"], "orig", "Computed by scripts/reproduce_table1.py. RF, SVM, LR and Gradient Boosting "
               "rows match dissertation Table 1; the XGBoost row is the added run.")

    st.markdown('<div class="section">② Validation: what is driving those scores?</div>', unsafe_allow_html=True)
    l, r = st.columns([1, 1.2])
    imp_o = RUNS["original"]["shap_imp"]
    fig = px.bar(imp_o.sort_values(), orientation="h", color_discrete_sequence=[CANCER],
                 title="Original run · XGBoost mean |SHAP|")
    l.plotly_chart(style(fig, 360).update_layout(showlegend=False, xaxis_title="mean |SHAP|", yaxis_title=""),
                   width="stretch")
    r.markdown(f"""
<div class="note">Explaining the original XGBoost with SHAP shows it relies almost entirely on
<b>Protein Length</b>, and that every centrality feature is exactly zero. Two pipeline issues explain this:<br><br>
<b>1 · Annotation shortcut.</b> {RUNS['original']['unannotated_share']:.0%} of network proteins have no UniProt
annotation, so their length is recorded as 0, and with no annotation text they can never match a cancer keyword.
"Length = 0" therefore means "always normal", which inflates accuracy and AUC.<br><br>
<b>2 · Centralities never stored.</b> In <code>ppi_1.py</code> the metric-saving code sits after a
<code>return</code>, so degree, betweenness, closeness, eigenvector and clustering features were all 0.<br><br>
The corrected run below classifies only annotated proteins, computes the centralities, and builds the
neighbour feature from training labels only.</div>""", unsafe_allow_html=True)

    st.markdown('<div class="section">③ Corrected run: same network, leakage removed</div>', unsafe_allow_html=True)
    cm_meta = RUNS["corrected"]["meta"]
    st.markdown(f"{cm_meta['classified']:,} annotated proteins from the same {cm_meta['nodes']:,}-protein network "
                f"({cm_meta['cancer_share']:.0%} cancer-labelled), same 70/30 split settings and hyperparameters.")
    render_run(RUNS["corrected"], "corr", "Computed by scripts/corrected_run.py. Network topology carries a real but "
               "modest signal (AUC ≈ 0.63): well above the majority baseline, but far below the original 0.91.")

    with st.expander("🎛️ Interactive model (top-2,000 hub network), used by the SHAP and Live Estimator tabs"):
        st.markdown('<div class="note">A separate XGBoost trained on the top-2,000 proteins by degree from the '
                    'high-confidence interactions (score &gt; 0.7), with real centralities and a training-label '
                    'neighbour feature. Used for the interactive views in this app.</div>', unsafe_allow_html=True)
        k = st.columns(5)
        kpi(k[0], f"{xgb['accuracy']:.1%}", "XGBoost accuracy", red=True)
        kpi(k[1], f"{xgb['precision']:.2f}", "Precision (cancer)")
        kpi(k[2], f"{xgb['recall']:.2f}", "Recall (cancer)")
        kpi(k[3], f"{xgb['auc']:.2f}", "ROC-AUC", red=True)
        kpi(k[4], f"{(y_test == y_test.mode()[0]).mean():.1%}", "Majority-class baseline")
        thr = st.slider("Decision threshold for XGBoost", 0.05, 0.95, 0.50, 0.05,
                        help="Lower the threshold to catch more cancer proteins (recall) at the cost of precision.")
        yhat = (xgb["proba"] >= thr).astype(int)
        k = st.columns(4)
        kpi(k[0], f"{accuracy_score(y_test, yhat):.1%}", "Accuracy @ threshold")
        kpi(k[1], f"{precision_score(y_test, yhat, zero_division=0):.2f}", "Precision")
        kpi(k[2], f"{recall_score(y_test, yhat):.2f}", "Recall")
        kpi(k[3], f"{f1_score(y_test, yhat):.2f}", "F1", red=True)
# ─────────────────────────────── SHAP ───────────────────────────────
with tabs[4]:
    st.markdown('<div class="section">Dissertation network (corrected run): Fig 7 & Fig 8, interactive</div>',
                unsafe_allow_html=True)
    l, r = st.columns([1, 1.35])
    rf_imp = RUNS["corrected"]["rf_imp"].sort_values()
    fig = px.bar(rf_imp, orientation="h", text_auto=".3f", color=rf_imp.index,
                 color_discrete_sequence=PALETTE[2:] + PALETTE[:2], title="Random Forest feature importance")
    l.plotly_chart(style(fig, 460).update_layout(showlegend=False, xaxis_title="importance", yaxis_title=""),
                   width="stretch")
    shc = RUNS["corrected"]["shap"]
    feats_c = [c for c in shc.columns if not c.startswith("val_") and c != "label"]
    order_c = shc[feats_c].abs().mean().sort_values().index.tolist()
    rng_c = np.random.default_rng(7)
    bc = []
    for f in feats_c:
        v = shc[f"val_{f}"]
        bc.append(pd.DataFrame({"SHAP": shc[f], "pos": order_c.index(f) + rng_c.uniform(-.33, .33, len(v)),
                                "Feature value": v.rank(pct=True), "Feature": f.replace("_", " "),
                                "Class": np.where(shc.label == 1, "Cancer", "Normal")}))
    bc = pd.concat(bc)
    fig = px.scatter(bc, x="SHAP", y="pos", color="Feature value", hover_data=["Feature", "Class"],
                     color_continuous_scale=[[0, "#008BFB"], [.5, "#9B59B6"], [1, "#FF0051"]],
                     title="XGBoost SHAP values (impact on model output)")
    fig.update_traces(marker=dict(size=3.5, opacity=.6))
    fig.update_yaxes(tickvals=list(range(len(order_c))), ticktext=[f.replace("_", " ") for f in order_c], title="")
    fig.add_vline(x=0, line_color="#9AA5B1")
    r.plotly_chart(style(fig, 460), width="stretch")
    st.caption("Same style as dissertation Fig 7 (Random Forest importance) and Fig 8 (SHAP), computed on the "
               "corrected run: centrality features (eigenvector, closeness, betweenness) carry the network signal.")
    st.markdown('<div class="section">SHAP feature importance: interactive model (top-2,000 hubs)</div>',
                unsafe_allow_html=True)
    imp = pd.DataFrame({"Feature": [NICE[f] for f in FEATURES], "Mean |SHAP|": np.abs(shap_vals).mean(0)}) \
        .sort_values("Mean |SHAP|")
    l, r = st.columns([1, 1.3])
    fig = px.bar(imp, x="Mean |SHAP|", y="Feature", orientation="h", text_auto=".3f",
                 color="Mean |SHAP|", color_continuous_scale=[[0, "#B8C7DD"], [1, CANCER]],
                 title="Global importance (mean |SHAP value|)")
    l.plotly_chart(style(fig, 460).update_coloraxes(showscale=False), width="stretch")

    # Beeswarm-style summary
    rng = np.random.default_rng(42)
    bees = []
    order = imp.Feature.tolist()
    for j, f in enumerate(FEATURES):
        v = nodes[f].values.astype(float)
        rank = pd.Series(v).rank(pct=True).values
        bees.append(pd.DataFrame({"Feature": NICE[f], "SHAP": shap_vals[:, j], "Feature value (percentile)": rank,
                                  "jitter": order.index(NICE[f]) + rng.uniform(-.32, .32, len(v)),
                                  "Gene": nodes.Gene}))
    bees = pd.concat(bees)
    fig = px.scatter(bees, x="SHAP", y="jitter", color="Feature value (percentile)", hover_data=["Feature", "Gene"],
                     color_continuous_scale=[[0, NORMAL], [.5, "#C9B6E4"], [1, CANCER]],
                     title="SHAP summary: each dot is a protein (red = high feature value)")
    fig.update_traces(marker=dict(size=3.5, opacity=.65))
    fig.update_yaxes(tickvals=list(range(len(order))), ticktext=order, title="")
    fig.add_vline(x=0, line_color="#9AA5B1")
    r.plotly_chart(style(fig, 460), width="stretch")

    st.markdown('<div class="section">Dependence plot</div>', unsafe_allow_html=True)
    l, r = st.columns([1, 2.4])
    dep = l.selectbox("Feature", FEATURES, index=int(np.argmax(np.abs(shap_vals).mean(0))),
                      format_func=lambda f: NICE[f])
    col_by = l.selectbox("Colour by", FEATURES, index=4, format_func=lambda f: NICE[f])
    l.markdown('<div class="note">Positive SHAP pushes a protein towards the <b>cancer</b> class. '
               'In both the corrected run and this model, degree and eigenvector centrality rank among the strongest '
               'predictors, '
               'consistent with network-medicine theory that disease genes cluster at hubs.</div>',
               unsafe_allow_html=True)
    j = FEATURES.index(dep)
    dd = pd.DataFrame({NICE[dep]: nodes[dep], "SHAP": shap_vals[:, j], NICE[col_by]: nodes[col_by],
                       "Gene": nodes.Gene, "Type": nodes.Type})
    fig = px.scatter(dd, x=NICE[dep], y="SHAP", color=NICE[col_by], hover_data=["Gene", "Type"],
                     color_continuous_scale="Viridis", title=f"SHAP dependence: {NICE[dep]}")
    if nodes[dep].max() > 50 * max(nodes[dep].median(), 1e-9):
        fig.update_xaxes(type="log")
    fig.add_hline(y=0, line_color="#9AA5B1")
    r.plotly_chart(style(fig, 420), width="stretch")

# ─────────────────────────────── Live estimator ───────────────────────────────
with tabs[5]:
    st.markdown('<div class="section">🎯 Live cancer-association estimator</div>', unsafe_allow_html=True)
    st.caption("Uses the XGBoost model retrained in this app on the public data. "
               "Start from a real protein or a typical profile, then move the sliders. "
               "The XGBoost model scores the profile and SHAP explains the score.")
    preset = st.selectbox("Start from", ["Median protein", "Median cancer protein", "Median normal protein"] +
                          sorted(nodes.Gene.astype(str).unique().tolist()), key="preset")
    if preset == "Median protein":
        base_row = nodes[FEATURES].median()
    elif preset == "Median cancer protein":
        base_row = nodes.loc[nodes.is_cancer == 1, FEATURES].median()
    elif preset == "Median normal protein":
        base_row = nodes.loc[nodes.is_cancer == 0, FEATURES].median()
    else:
        base_row = nodes.loc[nodes.Gene.astype(str) == preset, FEATURES].iloc[0]

    def sl(col, f, fmt, step):
        lo, hi = float(nodes[f].min()), float(nodes[f].quantile(.995))
        val = float(np.clip(base_row[f], lo, hi))
        return col.slider(NICE[f], lo, hi, val, step, format=fmt, key=f"sl_{f}_{preset}")

    c1, c2, c3 = st.columns(3)
    n_nodes = len(nodes)
    deg = c1.slider("Degree (interaction partners)", 1, int(nodes.Degree.quantile(.995)),
                    int(np.clip(base_row["Degree"], 1, nodes.Degree.quantile(.995))), 1, key=f"deg_{preset}")
    btw = sl(c1, "Betweenness_Centrality", "%.4f", 0.0001)
    clo = sl(c1, "Closeness_Centrality", "%.3f", 0.001)
    eig = sl(c2, "Eigenvector_Centrality", "%.4f", 0.0001)
    clu = sl(c2, "Clustering_Coefficient", "%.2f", 0.01)
    length = c2.slider("Protein length (aa)", 20, 5000, int(np.clip(base_row["Protein_Length"], 20, 5000)), 10,
                       key=f"len_{preset}")
    dna = c3.toggle("Has a DNA-binding domain", bool(base_row["DNA_Binding"]), key=f"dna_{preset}")
    nbr = c3.slider("Cancer neighbour ratio", 0.0, 1.0, float(base_row["Cancer_Neighbor_Ratio"]), 0.01,
                    key=f"nbr_{preset}", help="Share of the protein's interaction partners that are cancer-labelled")
    bs = c3.slider("Annotated binding sites", 0, int(nodes.Binding_Sites.quantile(.995)) + 1,
                   int(base_row["Binding_Sites"]), 1, key=f"bs_{preset}")

    x = pd.DataFrame([{"Degree_Centrality": deg / (n_nodes - 1), "Betweenness_Centrality": btw,
                       "Closeness_Centrality": clo, "Eigenvector_Centrality": eig,
                       "Clustering_Coefficient": clu, "Degree": deg, "Protein_Length": length,
                       "DNA_Binding": int(dna), "Binding_Sites": bs, "Cancer_Neighbor_Ratio": nbr}])[FEATURES]
    prob = float(xgb["model"].predict_proba(x)[0, 1])
    sv = explainer.shap_values(x)[0]

    l, r = st.columns([1, 1.5])
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob * 100, number=dict(suffix="%", font=dict(size=44, color=NAVY)),
        title=dict(text="P(cancer-associated)", font=dict(size=15, color=NAVY)),
        gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=CANCER if prob >= .5 else NORMAL, thickness=.3),
                   steps=[dict(range=[0, 35], color="#E3EEFF"), dict(range=[35, 65], color="#F3F4F6"),
                          dict(range=[65, 100], color="#FDE2E4")],
                   threshold=dict(line=dict(color=NAVY, width=3), value=50))))
    l.plotly_chart(style(fig, 330), width="stretch")
    verdict = ("🔴 **Likely cancer-associated**: the profile looks like a hub/bridge protein."
               if prob >= .65 else "🟡 **Borderline**: mixed signals from the network features."
               if prob >= .35 else "🔵 **Likely non-cancer**: a peripheral, low-centrality profile.")
    l.markdown(verdict)
    contrib = pd.DataFrame({"Feature": [NICE[f] for f in FEATURES], "SHAP": sv,
                            "Value": x.iloc[0].values}).sort_values("SHAP", key=np.abs).tail(9)
    fig = go.Figure(go.Bar(x=contrib.SHAP, y=contrib.Feature, orientation="h",
                           marker_color=[CANCER if v > 0 else NORMAL for v in contrib.SHAP],
                           text=[f"{v:+.3f}" for v in contrib.SHAP], textposition="outside",
                           customdata=contrib.Value, hovertemplate="%{y}: value %{customdata:.4g}<br>SHAP %{x:+.3f}"))
    fig.update_layout(title=f"Why? SHAP contributions (base value {float(np.ravel(explainer.expected_value)[0]):+.2f} log-odds)",
                      xaxis_title="← pushes to normal · pushes to cancer →")
    r.plotly_chart(style(fig, 380), width="stretch")

    ranks = nodes[TOPO].rank(pct=True)
    x_rank = pd.Series({f: (nodes[f] <= x.iloc[0][f]).mean() for f in TOPO})
    sim = nodes.assign(dist=((ranks - x_rank) ** 2).sum(axis=1)).nsmallest(6, "dist")
    st.markdown("**Most similar real proteins in the network**")
    st.dataframe(sim[["Gene", "Protein", "Type", "Degree", "Betweenness_Centrality", "Closeness_Centrality",
                      "Clustering_Coefficient", "Community"]], width="stretch", hide_index=True)

# ─────────────────────────────── NLP ───────────────────────────────
with tabs[6]:
    st.markdown('<div class="section">Text mining UniProt annotations</div>', unsafe_allow_html=True)
    st.caption(f"GO biological-process annotations of all {meta['human_proteins']:,} human proteins, "
               "compared between cancer-labelled and normal proteins (log₂ odds ratio).")
    l, r = st.columns(2)
    top_terms = pd.concat([go_terms.head(15), go_terms.tail(15)])
    top_terms = top_terms.assign(Group=np.where(top_terms.log_odds > 0, "Cancer-enriched", "Normal-enriched"))
    fig = px.bar(top_terms.sort_values("log_odds"), x="log_odds", y="term", orientation="h", color="Group",
                 color_discrete_map={"Cancer-enriched": CANCER, "Normal-enriched": NORMAL},
                 hover_data=["cancer_pct", "normal_pct"], title="Most discriminating GO terms")
    fig.update_yaxes(title="", tickfont=dict(size=10))
    l.plotly_chart(style(fig, 720), width="stretch")
    with r:
        tw = pd.concat([words.head(20), words.tail(12)])
        tw = tw.assign(Group=np.where(tw.log_odds > 0, "Cancer-enriched", "Normal-enriched"))
        fig = px.scatter(tw, x="normal_pct", y="cancer_pct", text="term", color="Group", size=np.abs(tw.log_odds) + .2,
                         color_discrete_map={"Cancer-enriched": CANCER, "Normal-enriched": NORMAL},
                         title="Words in GO annotations: % of cancer vs % of normal proteins", log_x=True, log_y=True)
        fig.update_traces(textposition="top center", textfont=dict(size=10))
        mx = max(tw.cancer_pct.max(), tw.normal_pct.max())
        fig.add_trace(go.Scatter(x=[.05, mx], y=[.05, mx], mode="lines", line=dict(dash="dash", color="#9AA5B1"),
                                 showlegend=False))
        st.plotly_chart(style(fig, 440), width="stretch")
        fig = px.bar(kw.head(15).sort_values("proteins"), x="proteins", y="keyword", orientation="h",
                     color_discrete_sequence=[NAVY], title="Which labelling keywords fire most often")
        st.plotly_chart(style(fig, 270), width="stretch")

    st.markdown('<div class="section">Data-quality insight: when “Cancer” is a crab</div>', unsafe_allow_html=True)
    l, r = st.columns([1.3, 1])
    fig = px.bar(orgs.sort_values("proteins"), x="proteins", y="organism", orientation="h",
                 color=orgs.sort_values("proteins").organism.str.contains("Chionoecetes|Scylla|Homo"),
                 color_discrete_map={True: CANCER, False: "#B8C7DD"},
                 title=f"Organisms in protein.xlsx ({meta['uniprot_rows']:,} UniProt rows)")
    l.plotly_chart(style(fig, 400).update_layout(showlegend=False), width="stretch")
    r.markdown(f"""
<div class="note">The raw UniProt export contains more <b>snow-crab</b> proteins
(<i>Chionoecetes opilio</i>, synonym <i>Cancer opilio</i>) than human ones, because <i>Cancer</i> is also a crab genus.
A naïve rule such as <code>'cancer' in str(row)</code> would label thousands of crab proteins as
“cancer-associated”.<br><br>
This app therefore filters to <b><i>Homo sapiens</i></b> ({meta['human_proteins']:,} proteins) before
labelling. It is a good example of why NLP-based labels need domain checks.</div>
""", unsafe_allow_html=True)

# ─────────────────────────────── Gallery ───────────────────────────────
with tabs[7]:
    REPORT = IMAGES / "report"
    st.markdown('<div class="section">Network figures from the project (README)</div>', unsafe_allow_html=True)
    readme = [("ppi_network_top2000.jpg", "Interactive PPI Network: Top 2000 (2,000 nodes · 96,732 edges)"),
              ("ppi_network_cancer_highlighted.jpg", "Cancer protein LDOC1 highlighted with its metadata"),
              ("ppi_network_cancer_vs_normal.jpg", "PPI network: cancer (red) vs normal (blue) proteins"),
              ("ppi_network_100nodes.jpg", "Network visualisation: top 100 nodes")]
    found = [(f, c) for f, c in readme if (IMAGES / f).exists()]
    cols = st.columns(2)
    for i_, (f, cap) in enumerate(found):
        cols[i_ % 2].image(str(IMAGES / f), caption=cap, width="stretch")

    st.markdown('<div class="section">Figures from the dissertation</div>', unsafe_allow_html=True)
    rep_figs = [("fig9_top100.jpg", "Fig 9: PPI network, top 100 proteins by degree"),
                ("fig9_top200.jpg", "Fig 9: PPI network, top 200 proteins by degree"),
                ("fig9_top500.jpg", "Fig 9: PPI network, top 500 proteins by degree"),
                ("fig4_roc.png", "Fig 4: ROC curves for the ML models"),
                ("fig5_confusion.png", "Fig 5: Confusion matrices"),
                ("fig7_rf_importance.png", "Fig 7: Random Forest feature importance"),
                ("fig8_shap.png", "Fig 8: SHAP values")]
    found = [(f, c) for f, c in rep_figs if (REPORT / f).exists()]
    for f, cap in found[:3]:
        st.image(str(REPORT / f), caption=cap, width="stretch")
    cols = st.columns(2)
    for i_, (f, cap) in enumerate(found[3:]):
        cols[i_ % 2].image(str(REPORT / f), caption=cap, width="stretch")
    if not found:
        st.info("Add the `images/report/` folder to the repo to show the dissertation figures here.")

st.markdown("---")
st.caption("Built with Streamlit · Anuja Gaikwad · MSc Data Science, Coventry University · "
           "Module 7150CEM · Supervisors: Dr Babak Jamshidi & Dr Omid Chatrabgoun")
