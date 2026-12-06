# 🧬 Protein-Protein Interaction Analysis: Cancer Protein Classification

> **Can a protein's position in the human interaction network predict whether it is cancer-associated?**
> MSc Data Science dissertation (Distinction), extended into a fully reproducible, interactive study:
> network construction, five machine-learning models, SHAP explainability, and a validation step that
> uncovered and corrected a hidden data-leakage shortcut.

### 🔴 [Open the live interactive app →](https://protein-to-protein-interaction-analysis.streamlit.app/)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![NetworkX](https://img.shields.io/badge/NetworkX-Graph_Analysis-2C5BB4?style=flat)
![XGBoost](https://img.shields.io/badge/XGBoost-FF6600?style=flat)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-9B59B6?style=flat)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=flat&logo=plotly&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)

---

## 📌 Overview

Proteins work together in networks, much like people in a social network. This project asks whether a
protein's **network position** (how many partners it has, whether it acts as a bridge, how central it is)
carries information about its role in cancer.

1. Built a human protein-protein interaction (PPI) network from **205,629 interactions** and annotated
   proteins with UniProt data (pathways, Gene Ontology terms, sequence features).
2. Labelled cancer-associated proteins with a keyword rule on UniProt annotations.
3. Engineered graph features (degree, betweenness, closeness, eigenvector centrality, clustering coefficient,
   Louvain communities, cancer-neighbour ratio).
4. Trained and compared **Random Forest, SVM, Logistic Regression, Gradient Boosting and XGBoost**.
5. Explained the models with **SHAP**, then **validated the pipeline**, found an annotation-bias shortcut and
   re-ran it leakage-free.

---

## 🎯 Research Question

**Main question:** Within the human protein-protein interaction network, do cancer-associated proteins occupy
measurably different positions from other proteins, and can those positions (degree, betweenness, closeness and
eigenvector centrality, clustering coefficient and community membership) be used by machine-learning models to
identify which proteins are associated with cancer?

| | Sub-question |
|---|---|
| **RQ1 · Topology** | Do cancer-associated proteins differ from other proteins in degree, centrality and clustering, and are they over-represented among the most connected hub proteins? |
| **RQ2 · Prediction** | How well can Random Forest, SVM, Logistic Regression, Gradient Boosting and XGBoost classify cancer association on a held-out test set, measured by ROC-AUC, precision, recall and F1? |
| **RQ3 · Explanation** | Which features drive the predictions according to SHAP, and do they agree with network-medicine theory that disease proteins cluster at hubs and bridges? |
| **RQ4 · Validity** | How much of the predictive performance remains once annotation bias and label leakage are removed, and what does that reveal about the true signal in network position? |

**Hypothesis (H1):** cancer-associated proteins have higher centrality than other proteins, and centrality
features improve classification over chance.
**Null hypothesis (H0):** network position carries no information about cancer association.

**Answers in brief:** RQ1, yes: cancer proteins are strongly over-represented among hubs (55% of the top 2,000 vs
31% overall). RQ2: ROC-AUC up to 0.915 in the original pipeline. RQ3: centrality features carry the network
signal once the pipeline is corrected. RQ4: after removing the annotation shortcut, ROC-AUC is about 0.63, so H0
is rejected, but the true signal is modest.

---

## 🔍 Key Findings

| | Finding |
|---|---|
| ✅ **Results reproduced exactly** | Re-running the original pipeline reproduces dissertation Table 1 and the Fig 5 confusion matrices to four decimal places |
| ⚡ **XGBoost scores best** | Added on the identical split: **ROC-AUC 0.915**, accuracy 87.0% (Gradient Boosting 0.913) |
| 🔎 **Validation caught a shortcut** | SHAP showed the original models relied on *whether a protein is annotated* (68% of network proteins have no UniProt annotation and so can never be labelled cancer), and that centrality features had never been stored |
| 🧪 **Honest signal after correction** | With the shortcut removed and real centralities computed, network topology still predicts cancer association (**ROC-AUC ≈ 0.63** vs a 57% majority baseline). The signal is real but modest |
| 🕸️ **Cancer proteins concentrate at hubs** | 55% of the top-2,000 most-connected proteins are cancer-labelled vs 31% of all human proteins; top hubs include **NTRK1, JUN, BRCA1, TRIM25, CUL3** |
| 📈 **Centrality carries the signal** | In the corrected run, eigenvector, closeness and betweenness centrality are the strongest network predictors (Random Forest importance and SHAP) |
| 🦀 **Data-quality catch** | The UniProt export contains more snow-crab (*Cancer opilio*) proteins than human ones. A naive `'cancer' in text` rule would mislabel them, so the analysis is restricted to *Homo sapiens* |

---

## 📈 Model Performance

### ① Original dissertation pipeline, reproduced (Table 1) + XGBoost
*100,000 interactions sampled (seed 42) → 23,389 proteins, 3,273 cancer-labelled · 70/30 stratified split · 7,017 test proteins*

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest | 0.852 | 0.471 | 0.460 | **0.466** | 0.899 |
| SVM (RBF) | **0.871** | **0.648** | 0.165 | 0.263 | 0.846 |
| Logistic Regression | 0.858 | 0.471 | 0.151 | 0.228 | 0.892 |
| Gradient Boosting | 0.869 | 0.566 | 0.257 | 0.353 | 0.913 |
| **XGBoost** *(added)* | 0.870 | 0.576 | 0.271 | 0.368 | **0.915** |

### ② Corrected pipeline, leakage removed
*Same network · only UniProt-annotated proteins (7,621; 43% cancer) · centralities computed · neighbour feature from training labels only*

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest | 0.597 | 0.540 | **0.411** | **0.467** | 0.605 |
| SVM (RBF) | **0.620** | 0.639 | 0.263 | 0.372 | 0.633 |
| Logistic Regression | 0.615 | **0.640** | 0.237 | 0.346 | 0.628 |
| Gradient Boosting | 0.617 | 0.614 | 0.294 | 0.398 | **0.635** |
| XGBoost | 0.614 | 0.606 | 0.290 | 0.393 | 0.631 |

> **Why the drop matters:** the gap between ① and ② is the size of the annotation-bias effect. Reporting
> both, and explaining the difference, is the core lesson of this project: a high score is only meaningful
> once you know what the model is actually learning.

---

## 🖥️ Interactive App

| Tab | What you can do |
|---|---|
| 🕸️ **Network Explorer** | Explore the top-100 → top-2,000 PPI network (2,000 nodes · 96,732 edges), hover for protein details, colour by cancer label or Louvain community, highlight any protein |
| 📊 **Topology Analysis** | Compare centralities of cancer vs normal proteins (Mann-Whitney tests), top cancer and normal hubs |
| 🤖 **Model Performance** | Table 1 reproduced, ROC curves, confusion matrices, validation and corrected run |
| 🔍 **SHAP Explainability** | Random Forest importance and SHAP summary (dissertation Fig 7 & 8 style), dependence plots |
| 🎯 **Live Estimator** | Set a protein's network profile with sliders and see the predicted probability with SHAP reasons |
| 📝 **NLP Insights** | Gene Ontology terms enriched in cancer vs normal proteins, keyword analysis, data-quality findings |
| 🖼️ **Gallery** | Original network figures and dissertation figures |

![Interactive PPI Network: Top 2000](images/ppi_network_top2000.jpg)

---

## ⚙️ Methodology

```
PPI_1.csv (1,048,575 human interaction records: BioGRID · IntAct · HPRD, UniProt IDs)
   + protein.xlsx (UniProt annotations, 228,789 entries)
        ↓
Network construction (NetworkX)
   • full network: interactions between annotated proteins → 205,629 edges
   • top-2,000 proteins by degree → 2,000 nodes · 96,732 edges (visual analysis)
        ↓
Cancer labelling: keyword rule on pathway, GO process, protein and gene names
   (p53, apoptosis, cell cycle, kinase, Wnt, MAPK, PI3K, DNA repair, …)
        ↓
Features: degree, degree / betweenness / closeness / eigenvector centrality, clustering coefficient,
           Louvain community, cancer-neighbour ratio, protein length, DNA binding, binding sites
        ↓
Models: RF · SVM · LR · Gradient Boosting · XGBoost (70/30 stratified split, seed 42)
        ↓
SHAP explainability → validation → corrected, leakage-free re-run
```

**XGBoost hyperparameters:** 100 estimators · learning rate 0.1 · max depth 3

---

## 🗂️ Repository Structure

```
Protein-to-Protein-Interaction-Analysis/
├── app.py                           # Streamlit app
├── requirements.txt
├── prepare_data.py                  # builds app_data/ from the raw data
├── .streamlit/config.toml           # app theme
├── app_data/                        # pre-computed network, features, NLP and model results
│   ├── nodes.csv · edges.csv · subgraphs.csv · meta.json
│   ├── nlp_go_terms.csv · nlp_words.csv · keyword_hits.csv · organisms.csv
│   ├── run_original/                # reproduced Table 1 + XGBoost
│   └── run_corrected/               # leakage-free run
├── scripts/
│   ├── reproduce_table1.py          # original pipeline (reproduces Table 1) + XGBoost
│   └── corrected_run.py             # corrected pipeline
├── data/
│   ├── PPI_all_pairs.csv.gz         # all interaction pairs (from PPI_1.csv)
│   └── PPI_sample100k_seed42.csv.gz # the 100k sample behind Table 1
├── protein_dataset.zip              # protein.xlsx (UniProt annotations)
├── codes.zip                        # original Google Colab scripts
├── images/                          # network figures + images/report/ dissertation figures
└── Gaikwad_Anuja_15328559_2025.pdf  # full dissertation
```

---

## 🚀 Reproduce the Results

```bash
git clone https://github.com/anujag14/Protein-to-Protein-Interaction-Analysis.git
cd Protein-to-Protein-Interaction-Analysis
pip install -r requirements.txt
unzip protein_dataset.zip                     # → protein_dataset/protein.xlsx

# Table 1 + XGBoost, and the corrected run
python scripts/reproduce_table1.py data/PPI_sample100k_seed42.csv.gz protein_dataset/protein.xlsx out_original
python scripts/corrected_run.py    data/PPI_sample100k_seed42.csv.gz protein_dataset/protein.xlsx out_corrected

# Rebuild the app data and launch the app
python prepare_data.py --pairs data/PPI_all_pairs.csv.gz
streamlit run app.py
```

---

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| Network analysis | NetworkX, centralities, clustering, Louvain communities |
| Machine learning | XGBoost, scikit-learn (RF, SVM, LR, Gradient Boosting) |
| Explainability | SHAP |
| NLP | Keyword labelling and Gene Ontology term mining on UniProt annotations |
| Statistics | Mann-Whitney U, chi-square |
| App & visuals | Streamlit, Plotly |

---

## ⚠️ Limitations & Next Steps

- **Labels** come from keyword matching on annotations, so they are noisy and favour well-studied proteins.
  Next: curated labels such as the COSMIC Cancer Gene Census.
- **Annotation bias**: well-studied proteins have more annotations and more recorded interactions.
- **In progress:** a bias-controlled benchmark of graph neural networks (GCN, GraphSAGE, GAT) against XGBoost
  and label propagation, with positive-unlabelled learning and protein-language-model (ESM-2) embeddings.

---

## 📄 Dissertation

[📥 Read the full dissertation (PDF)](Gaikwad_Anuja_15328559_2025.pdf). The figures and Table 1 reproduced
here come from its results section. This repository extends it with the XGBoost run, the validation and
the corrected pipeline.

| | |
|---|---|
| **Degree** | MSc Data Science, Distinction |
| **University** | Coventry University (2024/25) |
| **Module** | 7150CEM: Data Science Project |
| **Supervisors** | Dr Babak Jamshidi · Dr Omid Chatrabgoun |
| **Ethics approval** | P187770 (Coventry University) |

---

## 👩‍💻 Author

**Anuja Gaikwad**, MSc Data Science (Distinction), Coventry University
📧 anujag1430@gmail.com &nbsp;|&nbsp; 🔗 [LinkedIn](https://www.linkedin.com/in/anuja-gaikwad) &nbsp;|&nbsp; 🐙 [GitHub](https://github.com/anujag14)

## 📄 License

MIT License. Free to use and adapt with attribution.




