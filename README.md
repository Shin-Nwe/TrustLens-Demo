# TrustLens: Explainable & Responsible AI for lending decisions

TrustLens audits a mortgage-approval model before it reaches customers. It trains and compares
classifiers on US Home Mortgage Disclosure Act (HMDA) data, explains every decision, measures and
mitigates bias against protected groups, finds where the model systematically fails, and exports an
evidence-based audit report, including the run's estimated carbon footprint.

> Team: Shin Nwe Nyein, Montira Katudthong · Module: Programming for AI (55-710266), Sheffield Hallam University

## Features

| Area | What it does | Libraries |
|---|---|---|
| **Classification** | Class-balanced Logistic Regression, Random Forest and XGBoost; 5-fold CV; optional randomised tuning; approval threshold chosen to minimise an explicit business cost | scikit-learn, XGBoost |
| **Explainable AI** | Global SHAP importance and beeswarm, per-applicant waterfall with plain-English reasons, dependence plots, SHAP vs permutation-importance cross-check, proxy-variable experiment | SHAP, scikit-learn |
| **Clustering** | K-Means (silhouette-selected K) or HDBSCAN on SHAP values; UMAP/PCA map; segment error profiles and demographic composition | scikit-learn, umap-learn |
| **Advanced: fairness** | Fairlearn audit (four-fifths rule, demographic parity, equalised odds, false-denial gap); mitigation with ThresholdOptimizer (post-processing) and ExponentiatedGradient (in-processing); accuracy-fairness trade-off | Fairlearn |
| **Sustainability** | Energy and CO2e estimate for every compute step | CodeCarbon |
| **Reporting** | Markdown + JSON audit report built only from measured results | - |
| **Interfaces** | Streamlit web app *and* a command-line interface | Streamlit, argparse |

### Week 11 XAI lab

Select XGBoost in **Train & compare**, then open **Explain**. TrustLens uses `XGBClassifier` and SHAP `TreeExplainer`, the same combination as the lab's wine-quality example. **Global drivers** shows a beeswarm for held-out mortgage applications. **Single applicant** shows a waterfall of contributions to one prediction, alongside the lender's recorded outcome.

## Quick start

Requires Python 3.11 or 3.12 (both tested). All libraries are free and open source; no API keys.

```bash
cd TrustLens-Demo
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt

streamlit run app/streamlit_app.py # web app → http://localhost:8501
```

**macOS only:** XGBoost needs the OpenMP runtime. If you see `Library not loaded: libomp.dylib`,
run `brew install libomp` and start the app again.

On the home page, click **Try demo** to load synthetic sample data, or use **Add your dataset** to
upload an HMDA CSV (see `data/README.md`). Then follow the six steps; each page ends with a
*Continue* button to the next one.

### Running in VS Code (macOS)

1. *File → Open Folder…* and select `TrustLens-Demo`.
2. Open a terminal (*Terminal → New Terminal*) and run the Quick start commands above.
3. *Cmd+Shift+P → Python: Select Interpreter* → choose `./.venv/bin/python`. This removes Pylance
   "import could not be resolved" warnings.
4. Run `python -m pytest -q tests`, then `streamlit run app/streamlit_app.py`.

### Command line (no IDE or browser needed)

```bash
python -m trustlens.cli --synthetic
python -m trustlens.cli --data data/hmda_2024_<state>.csv --attribute age_group --rows 30000 --cost 5
python -m trustlens.cli --help
```

The CLI prints the leaderboard, top drivers, fairness comparison and segments, and writes
`reports/trustlens_audit.md`.

### Tests

```bash
python -m pytest -q tests
```

The suite (29 tests) covers HMDA parsing and cleaning (target definition, DTI bins, derived
loan-to-value, leakage removal, missing-column errors), the cost-based threshold, metric
consistency (precision / recall / F1 checked against scikit-learn and the confusion matrix), SHAP
additivity, detection of the bias planted in the synthetic data, both fairness mitigations,
clustering and report generation. Tests use synthetic data only.

GitHub Actions runs the tests and a CLI smoke test on Python 3.11 and 3.12 for every push.

**Last verified results** (clean virtual environments, December 2026):

| Check | Python 3.12.3 | Python 3.11.18 |
|---|---|---|
| `pytest -q tests` | 29 passed | 29 passed |
| `python -m trustlens.cli --synthetic --rows 20000` | completes in ~12 s | - |
| Browser walk-through of every page, tab and button (Playwright) | all steps passed | - |

The warnings printed by pytest come from inside Fairlearn (a pandas 3 `FutureWarning` /
`Pandas4Warning`) and do not affect results.

## How it works

```
HMDA CSV ─► data.py ─► train.py ─► explain.py ─► fairness.py ─► segments.py ─► report.py
           clean &     3 models +   SHAP, local    audit +        cluster SHAP   model card
           de-leak     cost-based   reasons,       2 mitigations  values         (MD + JSON)
                       threshold    proxy test
                         └──────────── carbon.py tracks every step ────────────┘
```

### Dataset and preprocessing

**Target:** `approved = 1` for action taken 1-2, `0` for 3 (denied). Withdrawn/incomplete files are dropped.
**Population:** home-purchase, first-lien, owner-occupied, single-family, closed-end loans.
**Model inputs:** loan amount, income, property value, loan-to-value, DTI (converted from HMDA bins),
loan term, loan-to-income, area income vs metro, metro median income, loan type, credit-score model,
co-applicant flag.
**Audit-only attributes (never inputs):** race/ethnicity, sex, age band.
**Removed as leakage:** denial reasons, interest rate, rate spread, loan costs, purchaser type, HOEPA status.
These are only known after (or because of) the decision, so using them would inflate accuracy.

Cleaning steps (each is logged with row counts on the **Data** page):
1. Check for the required HMDA columns and give a clear error if the file is not loan-level LAR data.
2. Apply the population filters above and build the target.
3. Convert HMDA text fields to numbers ("Exempt", "NA"), parse DTI bins such as `30%-<36%` to
   mid-points, and derive loan-to-value from loan amount / property value when the column is absent.
4. Drop rows missing loan amount, income, loan-to-value or DTI; drop optional inputs that are empty.
5. Remove implausible extremes outside the 0.5th-99.5th percentiles of the money and ratio columns.
6. Derive loan-to-income and has-co-applicant; group race/ethnicity, sex and age into audit groups.

Remaining missing values (for example property value) are imputed **inside** the model pipeline
(median for numbers, most frequent for categories), so imputation is fitted on training data only.

### Models and why they were chosen

| Model | Settings | Reason |
|---|---|---|
| Logistic Regression | scaled inputs, one-hot categories, `class_weight="balanced"` | Transparent baseline; coefficients are easy to explain |
| Random Forest | 250 trees, depth 12, `balanced_subsample` | Captures non-linear effects and interactions, robust to outliers |
| XGBoost | 300 trees, depth 4, lr 0.05, `scale_pos_weight`; optional `RandomizedSearchCV` (10 draws, 3-fold) | Usually strongest on tabular data; exact SHAP values via `TreeExplainer` |

Evaluation design:
- Stratified **60 / 20 / 20** train / validation / test split (fixed random seed).
- **5-fold stratified cross-validation** ROC-AUC on the training set (mean ± std on the leaderboard).
- The approval **threshold** is chosen on the **validation** set to minimise business cost
  (a wrong approval costs *k* × a wrong denial; *k* = 5 by default, adjustable).
- The **recommended model** is the one with the lowest validation cost, so the test set is never
  used for selection. All reported metrics are on the untouched test set.
- Metrics: ROC-AUC, PR-AUC (denied), accuracy, balanced accuracy, precision / recall / F1 for the
  denied class, macro F1, average business cost, confusion matrix and a per-class report.
  Denial is the minority class (about 10-12 % in HMDA), so balanced accuracy, recall and precision
  on denials are more informative than plain accuracy.

### Explainability, fairness and segments

- **SHAP** (`TreeExplainer` for tree models, `LinearExplainer` for LR) gives global importance,
  per-applicant waterfalls and dependence plots. A **permutation-importance** cross-check confirms
  the ranking does not depend on one method. The **proxy experiment** adds census-tract minority
  share as an input to see whether the model would use geography as a stand-in for race.
- **Fairlearn** `MetricFrame` audits approval rate, disparate-impact ratio (four-fifths rule),
  demographic parity, equalised odds and the false-denial-rate gap for race/ethnicity, sex or age.
  Groups smaller than the minimum size are excluded rather than reported on noisy numbers.
  Mitigation compares **ThresholdOptimizer** (post-processing) and **ExponentiatedGradient**
  (in-processing), both fitted on the validation/training data and evaluated on the test set.
  The app reports honestly when mitigation does *not* reduce the gap.
- **Error segments:** K-Means (K chosen by silhouette) or HDBSCAN on SHAP values, shown on a UMAP
  map, to find groups of applications where the model makes systematically more errors.

## Project structure

```
trustlens/            core package (no UI code, fully testable)
  config.py           schema, feature lists, leakage list, palette
  data.py             HMDA cleaning pipeline with step-by-step log
  synthetic.py        HMDA-format demo data with planted biases
  train.py            models, CV, tuning, cost-based threshold
  explain.py          SHAP, permutation check, proxy experiment
  fairness.py         Fairlearn audit + mitigation
  segments.py         SHAP-space clustering and profiling
  carbon.py           CodeCarbon wrapper
  report.py           audit report generator
  cli.py              command-line interface
app/
  streamlit_app.py    entry point and navigation
  ui.py               design system: hero, KPI cards, insights, panels, progress
  assets/             logo and icon (SVG)
  views/              one file per page
tests/                pytest suite
docs/                 team notes
```

## Known limitations

- **Results shown in tests, the demo and the CLI example are from synthetic data** generated by
  `trustlens/synthetic.py` in HMDA format with deliberately planted biases. They are not findings
  about real lenders. Real conclusions need the real HMDA file (see `data/README.md`).
- Public HMDA data has **no credit scores**, so group differences may partly reflect unobserved
  creditworthiness. Disparities are indicators for investigation, not proof of discrimination.
- The label is the lender's historical decision, so the model learns past behaviour, including bias.
- ThresholdOptimizer needs the protected attribute at decision time, which may be unlawful in production.
- CodeCarbon figures are estimates.
- Outlier trimming (step 5) uses percentiles of the whole cleaned file before the split. This only
  removes implausible records and does not use the target, but strictly it is computed before the
  test set is separated.
- The cost ratio (default 5:1) is an assumption; a real lender would set it from its own losses.
- Large state files are sampled (default 50,000 rows, stratified) to keep run time reasonable on a laptop.

## Ethical considerations

- Protected attributes (race/ethnicity, sex, age) are **never** model inputs; they are used only to
  audit outcomes. Proxies (such as tract minority share) are tested, not used by default.
- HMDA public data is anonymised and published by the CFPB for exactly this kind of fair-lending
  analysis. No personal data is collected by the app; uploaded files stay in the user's session.
- The model reproduces historical lender decisions, which may themselves be biased. TrustLens is an
  **audit and decision-support** tool, not an automatic approval system; a human must stay in the loop.
- Adverse-action reasons from SHAP are approximations of the model, not legal explanations.

## Deployment (free)

Push the repository to GitHub, then deploy `app/streamlit_app.py` on
[Streamlit Community Cloud](https://streamlit.io/cloud) (free). Use the synthetic data or a small
state extract online. Large files are better analysed locally.

## Tested with

Python 3.12.3 · streamlit 1.68.0 · pandas 3.1.2 · numpy 2.5.5 · scikit-learn 1.10.0 · xgboost 3.4.1 ·
shap 0.54.1 · fairlearn 0.15.0 · umap-learn 0.6.0 · plotly 7.2.0 · codecarbon 3.3.3

Python 3.11.18 · scikit-learn 1.9.1 · xgboost 3.2.0 · shap 0.51.0 (other versions as above).

## Data source

FFIEC / CFPB Home Mortgage Disclosure Act public Loan/Application Register, 2024.
https://ffiec.cfpb.gov/data-browser/
