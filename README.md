# Auditing Data Poisoning in Learning Analytics via Explainable Machine Learning

Code, notebooks, and results supporting the paper *"Auditing Data Poisoning in Learning Analytics via Explainable Machine Learning"* (submitted to the IAES International Journal of Artificial Intelligence, IJ-AI).

## What this study does

Two research questions are investigated using the real Open University Learning Analytics Dataset (OULAD, N = 32,593):

- **RQ1:** How robust are four common classifiers (Logistic Regression, Decision Tree, Random Forest, XGBoost) to two data-poisoning attacks (label-flipping and clean-label feature perturbation), across poisoning rates from 5% to 30%, replicated across 5 independent seeds?
- **RQ2:** Can a SHAP-based, per-class Isolation Forest audit layer detect which specific training records were poisoned — and how does it compare against simpler baseline detectors, and across different base-model architectures?

A reduced-scope replication on a second, structurally unrelated dataset (UCI's *Predict Students' Dropout and Academic Success*) is also included, testing whether the central findings generalize beyond OULAD.

## Repository structure

```
.
├── src/
│   ├── data_preprocessing.py   # Loads raw OULAD CSVs, builds features, clean train/test split
│   └── poisoning.py            # Label-flipping and clean-label feature-perturbation attacks
├── notebooks/
│   ├── 01_train_models_multiseed.ipynb        # RQ1: 4 models × 2 attacks × 5 rates × 5 seeds  → Table 1, Figure 1
│   ├── 02_explain_detect_original.ipynb        # SHAP audit layer + fidelity/stability            → Figures 2, 3, 5, 6
│   ├── 03_explain_detect_baselines.ipynb       # RQ2: proposed method vs. 3 baseline detectors     → Table 2, Figures 7–8
│   ├── 04_explain_detect_model_agnostic.ipynb  # RQ2: audit layer on XGBoost/RF/LogReg              → Table 3, Figures 9–10
│   └── 05_generalizability_check.ipynb         # Reduced-scope replication on UCI dataset          → Table 5, Figures 11–12
└── results/
    ├── rq1_*.csv                        # Raw per-seed results, aggregated mean±SD, significance tests (Table 1)
    ├── rq2_baselines_*.csv              # Detection layer vs. baselines (Table 2, Table 4)
    ├── rq2_model_agnostic_*.csv         # Detection layer across base models (Table 3)
    └── generalizability_*.csv           # Second-dataset replication results (Table 5)
```

## Reproducing this study

1. **Get the data.** OULAD is public but its license does not permit redistribution, so it is not included here. Download it from https://analyse.kmi.open.ac.uk/open_dataset and place the seven CSV files under `data/raw/`.
2. **Preprocess.**
   ```
   pip install pandas scikit-learn
   python src/data_preprocessing.py --raw-dir data/raw --out-dir data/processed
   ```
   This produces `data/processed/train_clean.csv` and `test_clean.csv` (never poisoned).
3. **Run the notebooks**, in the order listed above, in Google Colab (recommended — each notebook installs its own dependencies in its first cell) or locally with Jupyter. Notebooks 01–04 need `train_clean.csv`/`test_clean.csv` from step 2 (upload as a zip when prompted, or adjust the upload cell to read from local disk). Notebook 05 downloads its own dataset directly and needs no upload.
4. Each notebook has a `QUICK_TEST` toggle for a fast (~1–2 minute) validation run before committing to the full multi-seed sweep (10–45 minutes depending on the notebook).

## Poisoning attacks

Implemented in `src/poisoning.py`:
- **Label-flipping** — randomly flips the assigned at-risk label for a sampled fraction of training records.
- **Clean-label feature perturbation** — shifts the two features most predictive of at-risk status 75% of the way toward the not-at-risk class mean (plus noise) for genuinely at-risk students, without changing their label. See the paper's Methods section ("Threat-model justification") for why 75%, not 100%, was chosen.

Both attacks return the poisoned data together with the exact ground-truth mask of which records were poisoned, used to evaluate the detection layer in notebooks 02–05.

## Key findings (see the paper for full detail)

- No single model is uniformly most robust to poisoning: Random Forest's advantage over XGBoost is statistically significant only under label-flipping at high contamination (≥30%); XGBoost is significantly more robust under feature-perturbation throughout.
- A trivial confidence-disagreement baseline dramatically outperforms the proposed SHAP-based audit layer for detecting label-flipping, but the SHAP-based layer is the only tested method that meaningfully detects the stealthier clean-label feature-perturbation attack.
- This audit mechanism generalizes across three base-model architectures (XGBoost, Random Forest, Logistic Regression) without collapsing to chance-level detection for any of them.
- Both findings replicate on a second, structurally unrelated dataset.

## Citation

If you use this code, please cite the paper (full citation to be added once published) and the underlying datasets:

> Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset. *Scientific Data*, 4, 170171. https://doi.org/10.1038/sdata.2017.171

> Realinho, V., Machado, J., Baptista, L., & Martins, M. V. (2022). Predicting Student Dropout and Academic Success. *Data*, 7(11), 146. https://doi.org/10.3390/data7110146

## License

Code in this repository is released under the MIT License (see `LICENSE`). This does not apply to OULAD or the UCI dataset, which retain their own respective licenses.
