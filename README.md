https://github.com/janole-larsen/machine_learning_drift.git

# ⚙️ Data Drift and Model Robustness Analysis

This repository contains Python notebooks and scripts for exploring and demonstrating **Data Drift (Concept Drift & Covariate Shift)** in Machine Learning and **Prompt Drift** in Large Language Models (LLMs).

The core focus is on:

1.  **Synthetic Data Drift Generation:** Creating controlled drift scenarios (Covariate Shift, Label Shift, Concept Drift) for rigorous testing.
2.  **Drift Detection:** Applying statistical methods (PSI, $\chi^2$) and visualization (PCA, distributions over time) to identify and quantify drift.
3.  **Model Robustness:** Evaluating the performance decay of different ML models under drift when trained only on baseline data.
4.  **Retraining Strategies:** Comparing the effectiveness of various retraining strategies (No Retraining, Periodic, Sliding Window) to mitigate performance degradation.
5.  **LLM Prompt Drift:** A demonstration of how subtle changes in prompt wording affect the semantic embedding space.
6.  **Tabular Deep Learning:** A demo of the $\text{Mamba}$ architecture for tabular data using the `mambular` library.

---

## 📁 Repository Structure
```
.
├── src/
│   ├── ml_drift.ipynb           # Haupt-Notebook: ML Data Drift, Modellrobustheit, Retraining-Strategien.
│   ├── llm_drift.ipynb          # Demo: Prompt/Embedding Drift in Large Language Models (LLMs).
│   ├── mambular.ipynb           # Demo: Mamba-Architektur für Deep Learning auf tabellarischen Daten.
│   └── scripts/                 # Kern-Python-Module mit Hilfsfunktionen.
│       ├── synthesize.py        # Funktionen zur Injektion von kontrolliertem Data Drift.
│       ├── drift_detection.py   # Statistische Drift-Metriken (PSI, Chi-Squared).
│       ├── model.py             # ML-Modelltraining, Evaluierung und Retraining-Strategien.
│       ├── eda.py               # Explorative Datenanalyse und Visualisierung.
│       └── ...                  # (Weitere Skripte: preprocess.py, llm.py, mambular.py)
├── data/
│   └── car_data.csv             # Rohdaten für die ML-Drift-Experimente.
├── README.md                    # Diese Datei.
└── requirements.txt             # Liste der benötigten Python-Pakete.
```

---

## 🚀 ML Drift Analysis (`src/ml_drift.ipynb`)

This notebook walks through a complete end-to-end drift simulation on the "Car Evaluation" dataset.

### 1. Data Synthesis and Drift Types

The baseline data is synthetically modified over four chronological 'years' to simulate real-world drift scenarios:

| Year | Drift Type Applied | Key Change | Effect on $\mathbf{P}(\mathbf{X})$ and $\mathbf{P}(Y|\mathbf{X})$ |
| :--- | :--- | :--- | :--- |
| **Year 1** | *Baseline* | Original data distribution. | - |
| **Year 2** | **Covariate Shift** | Increase in demand for family cars (`persons = more`). | $\mathbf{P}(\mathbf{X})$ changes (feature distribution). |
| **Year 3** | **Label Shift** | Stricter evaluation leading to more `unacc` cars. | $\mathbf{P}(Y)$ changes (label distribution). |
| **Year 4** | **Concept Drift** | Safety features become relatively more important for the target label. | $\mathbf{P}(Y|\mathbf{X})$ changes (feature-label relationship). |

### 2. Drift Detection Results

The analysis uses **Population Stability Index (PSI)** and **Chi-Squared ($\chi^2$) Tests** to quantify the shift:

* **Covariate Shift (Year 2):** Feature `persons` shows the highest **PSI** (high drift), confirming the change in $\mathbf{P}(\mathbf{X})$.
* **Concept Drift (Year 4):** Feature `safety` shows low PSI (stable $\mathbf{P}(\mathbf{X})$) but highly significant $\chi^2$ results compared to the baseline, indicating a change in the $\mathbf{P}(Y|\mathbf{X})$ relationship.


### 3. Model Robustness & Retraining

Models are trained once on Year 1 (baseline) data and then evaluated on all subsequent years (1-4).

* **Robustness:** All models exhibit a significant performance drop (measured by F1-Score and Recall) by Year 4, confirming that drift substantially degrades model quality. **Ensemble models** (Gradient Boosting, Bagging) show higher inherent robustness compared to **Logistic Regression**.
* **Retraining:** The notebook evaluates three strategies: **No Retraining**, **Periodic Retraining**, and **Sliding Window Retraining**. Retraining significantly mitigates performance loss, with the best strategy depending on the model and the specific drift pattern.


---

## 💬 LLM Prompt Drift (`src/llm_drift.ipynb`)

This demonstration explores the impact of prompt wording on the resulting semantic embeddings using a pre-trained LLM embedding model.

* **Input Drift (Synonyms):** Minor changes (e.g., "crash tests" $\rightarrow$ "crash evaluations") result in high cosine similarity ($\approx 0.94$).
* **Semantic/Domain Drift:** Moderate or domain-specific changes (e.g., changing context from "car safety" to "autonomous system") result in a strong drop in similarity ($\approx 0.30 - 0.47$), showing that **domain drift** is a severe form of LLM input drift.


---

## 🤖 Tabular Mamba Demo (`src/mambular.ipynb`)

This is a quick demo of how to use the `mambular` library, which implements the **Mamba (State Space Model)** architecture for tabular deep learning, offering an alternative to standard Transformer or MLP-based models.

---

## 🛠️ Requirements

The required libraries can be installed using `pip`:

```bash
pip install -r requirements.txt