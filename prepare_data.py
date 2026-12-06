"""
prepare_data.py: builds the small, pre-computed files the Streamlit app loads.

Run once locally (takes ~1-3 minutes), then commit the `app_data/` folder:

    python prepare_data.py                       # GO functional-association network (default)
    python prepare_data.py --pairs data/PPI_all_pairs.csv.gz     # dissertation top-2000 network (used by the app)

Why pre-compute? protein.xlsx is ~229k rows across many organisms. Parsing it and
computing betweenness / closeness / eigenvector centrality on Streamlit Community
Cloud at every cold start would be slow and close to the memory limit, so the app
reads compact CSVs instead and trains the models live on ~2,000 proteins.

Pipeline (mirrors the dissertation code in codes.zip):
  1. Load UniProt annotations (protein.xlsx) and keep Homo sapiens proteins.
  2. Label cancer vs normal with the keyword rule from `_identify_cancer_proteins`.
  3. Build the network:
       • --ppi given  → edges from 'Protein A' / 'Protein B' columns (score > 0.7 if present)
       • otherwise    → GO functional-association edges: two proteins are linked when
                        they share >= 2 specific GO biological-process terms (terms with
                        2-40 human members). GO terms containing any cancer keyword are
                        excluded from edge-building so the label is not baked into edges.
  4. Keep the top-2,000 proteins by degree (as in the dissertation) and drop isolates.
  5. Compute degree, betweenness, closeness, eigenvector, clustering + Louvain communities.
  6. NLP: term frequencies / log-odds of GO terms and words, cancer vs normal.
  7. Write app_data/*.csv + meta.json.
"""

import argparse
import json
import re
import zipfile
from collections import Counter
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "app_data"

# Keyword list copied from ComprehensivePPIAnalyzer._identify_cancer_proteins (ppi.py)
CANCER_KEYWORDS = [
    "p53", "cell cycle", "apoptosis", "dna repair", "tumor", "oncogene", "proliferation",
    "metastasis", "cancer", "mapk", "pi3k", "akt", "wnt", "tp53", "brca", "oncology",
    "carcinoma", "neoplasm", "malignant", "mutation", "growth factor", "kinase",
    "transcription factor", "cell division", "angiogenesis", "mtor", "jak", "stat", "nf-kappa",
]
TOP_N = 2000
GO_RE = re.compile(r"([^;\[]+?)\s*\[(GO:\d{7})\]")
STOP = set("""a an the of to in and or by via from into on at for with as is are be process
regulation positive negative cellular cell protein involved response signaling pathway""".split())


def load_proteins() -> pd.DataFrame:
    for p in [ROOT / "protein.xlsx", ROOT / "data" / "protein.xlsx", ROOT / "protein_dataset" / "protein.xlsx"]:
        if p.exists():
            return pd.read_excel(p)
    z = ROOT / "protein_dataset.zip"
    with zipfile.ZipFile(z) as zf:
        with zf.open("protein_dataset/protein.xlsx") as f:
            return pd.read_excel(f)


def label(row) -> int:
    text = " ".join(str(row.get(c, "")) for c in
                    ["Pathway", "Gene Ontology (biological process)", "Protein names", "Gene Names"]).lower()
    return int(any(k in text for k in CANCER_KEYWORDS))


def go_terms(s):
    if not isinstance(s, str):
        return []
    return [(gid, name.strip()) for name, gid in GO_RE.findall(s)]


def build_go_network(h: pd.DataFrame) -> nx.Graph:
    members, names = {}, {}
    for entry, s in zip(h["Entry"], h["Gene Ontology (biological process)"]):
        for gid, name in go_terms(s):
            members.setdefault(gid, set()).add(entry)
            names[gid] = name.lower()
    shared = Counter()
    for gid, mem in members.items():
        if not (2 <= len(mem) <= 40):
            continue
        if any(k in names[gid] for k in CANCER_KEYWORDS):
            continue
        for a, b in combinations(sorted(mem), 2):
            shared[(a, b)] += 1
    G = nx.Graph()
    G.add_weighted_edges_from((a, b, w) for (a, b), w in shared.items() if w >= 2)
    return G


def build_ppi_network(path: Path, entries: set) -> nx.Graph:
    ppi = pd.read_excel(path) if path.suffix in (".xlsx", ".xls") else pd.read_csv(path)
    a = "Protein A" if "Protein A" in ppi.columns else "protein1"
    b = "Protein B" if "Protein B" in ppi.columns else "protein2"
    if "Interaction Score" in ppi.columns:
        ppi = ppi[ppi["Interaction Score"].fillna(1) > 0.7]
    G = nx.Graph()
    for x, y in zip(ppi[a], ppi[b]):
        if x != y and x in entries and y in entries:
            G.add_edge(x, y, weight=1)
    return G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppi", type=Path, default=None, help="optional PPI.xlsx / .csv with Protein A / Protein B")
    ap.add_argument("--pairs", type=Path, default=None,
                    help="all PPI pairs (Protein A, Protein B); builds the dissertation/README network: every "
                         "interaction whose two proteins are in protein.xlsx, no score filter (ppi_4.py)")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    print("Loading protein.xlsx …")
    df = load_proteins()
    n_all = len(df)
    h = df[df["Organism"].astype(str).str.startswith("Homo sapiens")].copy()
    h["is_cancer"] = h.apply(label, axis=1)
    print(f"  {n_all:,} UniProt rows → {len(h):,} human proteins, {h.is_cancer.mean():.1%} cancer-labelled")

    nd = h
    if args.pairs:
        df["is_cancer"] = df.apply(label, axis=1)
        nd = df  # every annotated protein can be a node, as in ppi_4.py
        pairs = pd.read_csv(args.pairs)
        ids = set(df["Entry"])
        keep = pairs["Protein A"].isin(ids) & pairs["Protein B"].isin(ids)
        G = nx.Graph()
        G.add_nodes_from(df["Entry"])  # insertion order = file order, so degree ties break as in ppi_4.py
        G.add_edges_from(zip(pairs["Protein A"][keep], pairs["Protein B"][keep]))
        source = "Protein-protein interactions from PPI_1.csv (BioGRID · IntAct · HPRD), proteins annotated in UniProt"
    elif args.ppi:
        G = build_ppi_network(args.ppi, set(h["Entry"]))
        source = f"Protein-protein interactions from {args.ppi.name} (score > 0.7)"
    else:
        G = build_go_network(h)
        source = "GO functional-association network (proteins sharing ≥2 specific GO biological-process terms)"
    print(f"  full network: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
    full_nodes, full_edges = G.number_of_nodes(), G.number_of_edges()
    ranked = [n for n, _ in sorted(G.degree(), key=lambda x: x[1], reverse=True)]
    lab_all = dict(zip(nd["Entry"], nd["is_cancer"]))
    _t = nd.drop(columns="is_cancer").astype(object).fillna("nan").astype(str).agg(" ".join, axis=1).str.lower()
    text_all = dict(zip(nd["Entry"], _t.str.contains("cancer").astype(int)))
    sub_rows = []
    for N in [100, 200, 500, 1000, 2000, 5000]:
        SS = G.subgraph(ranked[:N]).copy()
        SS.remove_nodes_from(list(nx.isolates(SS)))
        dg = [d for _, d in SS.degree()]
        sub_rows.append({"Subgraph": f"Top {N}", "Nodes": SS.number_of_nodes(), "Edges": SS.number_of_edges(),
                         "Average degree": round(2 * SS.number_of_edges() / SS.number_of_nodes(), 2),
                         "Degree range": f"{min(dg)} to {max(dg)}",
                         "Cancer (keyword rule)": int(sum(lab_all[n] for n in SS)),
                         "Cancer ('cancer' text match)": int(sum(text_all[n] for n in SS)),
                         "Density": round(nx.density(SS), 4)})
    pd.DataFrame(sub_rows).to_csv(OUT / "subgraphs.csv", index=False)

    top = [n for n, _ in sorted(G.degree(), key=lambda x: x[1], reverse=True)[:TOP_N]]
    S = G.subgraph(top).copy()
    S.remove_nodes_from(list(nx.isolates(S)))
    print(f"  top-{TOP_N} subgraph: {S.number_of_nodes():,} nodes, {S.number_of_edges():,} edges")

    print("Computing centralities …")
    deg_c = nx.degree_centrality(S)
    btw = nx.betweenness_centrality(S, normalized=True, k=min(500, S.number_of_nodes()), seed=42)
    clo = nx.closeness_centrality(S)
    try:
        eig = nx.eigenvector_centrality(S, max_iter=1000, tol=1e-6)
    except nx.PowerIterationFailedConvergence:
        eig = nx.pagerank(S)
    clu = nx.clustering(S)
    comms = nx.community.louvain_communities(S, seed=42)
    comm_of = {n: i for i, c in enumerate(sorted(comms, key=len, reverse=True)) for n in c}
    print("Computing layout …")
    pos = nx.spring_layout(S, seed=42, k=1.5 / np.sqrt(S.number_of_nodes()), iterations=60)
    order = [n for n, _ in sorted(S.degree(), key=lambda x: x[1], reverse=True)]
    pos_n = {}
    for N in [100, 200, 500, 1000]:
        sub = S.subgraph(order[:N])
        pos_n[N] = nx.spring_layout(sub, seed=42, k=1.5 / np.sqrt(N), iterations=100)

    info = nd.drop_duplicates("Entry", keep="last").set_index("Entry")
    rows = []
    for n in S.nodes():
        r = info.loc[n]
        gene = str(r["Gene Names"]).split()[0] if isinstance(r["Gene Names"], str) else n
        pname = re.split(r" \(|\[", str(r["Protein names"]))[0][:80]
        pw = r["Pathway"]
        pw = re.sub(r"\{.*?\}", "", pw).replace("PATHWAY:", "").strip(" .;") if isinstance(pw, str) else ""
        rows.append({
            "Entry": n, "Gene": gene, "Protein": pname,
            "is_cancer": int(r["is_cancer"]),
            "Degree": S.degree(n),
            "Degree_Centrality": deg_c[n],
            "Betweenness_Centrality": btw[n],
            "Closeness_Centrality": clo[n],
            "Eigenvector_Centrality": eig[n],
            "Clustering_Coefficient": clu[n],
            "Community": comm_of[n],
            "Protein_Length": int(r["Length"]),
            "DNA_Binding": int(isinstance(r["DNA binding"], str)),
            "Binding_Sites": str(r["Binding site"]).count("BINDING") if isinstance(r["Binding site"], str) else 0,
            "Pathway": pw[:120],
            "x": pos[n][0], "y": pos[n][1],
            **{f"{a}{N}": (pos_n[N][n][i] if n in pos_n[N] else np.nan)
               for N in pos_n for i, a in enumerate("xy")},
            "Cancer_Text_Match": int(text_all.get(n, 0)) if args.pairs else int(r["is_cancer"]),
            "Organism": re.sub(r"\s*\(.*", "", str(r["Organism"])),
            "Full_Name": str(r["Protein names"])[:140],
        })
    nodes = pd.DataFrame(rows)
    nodes.round(6).to_csv(OUT / "nodes.csv", index=False)
    pd.DataFrame(list(S.edges()), columns=["source", "target"]).to_csv(OUT / "edges.csv", index=False)

    # ---- NLP: GO-term and word log-odds, cancer vs normal (all human proteins) ----
    print("NLP term analysis …")
    term_c, term_n, word_c, word_n = Counter(), Counter(), Counter(), Counter()
    for s, lab in zip(h["Gene Ontology (biological process)"], h["is_cancer"]):
        terms = {name.lower() for _, name in go_terms(s)}
        words = {w for t in terms for w in re.findall(r"[a-z][a-z\-]{2,}", t) if w not in STOP}
        (term_c if lab else term_n).update(terms)
        (word_c if lab else word_n).update(words)
    n_c, n_n = int(h.is_cancer.sum()), int((1 - h.is_cancer).sum())

    def logodds(c, nrm, min_count=25):
        keys = [k for k in set(c) | set(nrm) if c[k] + nrm[k] >= min_count]
        out = pd.DataFrame({"term": keys,
                            "cancer_count": [c[k] for k in keys],
                            "normal_count": [nrm[k] for k in keys]})
        out["cancer_pct"] = 100 * out.cancer_count / n_c
        out["normal_pct"] = 100 * out.normal_count / n_n
        out["log_odds"] = np.log2(((out.cancer_count + 1) / (n_c + 1)) / ((out.normal_count + 1) / (n_n + 1)))
        return out.sort_values("log_odds", ascending=False)

    logodds(term_c, term_n).round(4).to_csv(OUT / "nlp_go_terms.csv", index=False)
    logodds(word_c, word_n, 50).round(4).to_csv(OUT / "nlp_words.csv", index=False)

    # Keyword hit counts (which rule fired)
    kw_hits = Counter()
    for _, r in h[h.is_cancer == 1].iterrows():
        text = " ".join(str(r.get(c, "")) for c in
                        ["Pathway", "Gene Ontology (biological process)", "Protein names", "Gene Names"]).lower()
        kw_hits.update(k for k in CANCER_KEYWORDS if k in text)
    pd.DataFrame(kw_hits.most_common(), columns=["keyword", "proteins"]).to_csv(OUT / "keyword_hits.csv", index=False)

    org = df["Organism"].astype(str).str.replace(r"\s*\(.*", "", regex=True).value_counts().head(12)
    org.rename_axis("organism").reset_index(name="proteins").to_csv(OUT / "organisms.csv", index=False)

    meta = {
        "network_source": source,
        "uniprot_rows": int(n_all), "human_proteins": int(len(h)),
        "human_cancer_share": round(float(h.is_cancer.mean()), 4),
        "full_nodes": full_nodes, "full_edges": full_edges,
        "sub_nodes": S.number_of_nodes(), "sub_edges": S.number_of_edges(),
        "communities": len(comms),
        "modularity": round(nx.community.modularity(S, comms), 4),
        "density": round(nx.density(S), 6),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
