# Team guide: owning, refining and defending TrustLens

This codebase started from an AI-generated foundation. Your brief permits **AITS Level 3**: AI may
develop many aspects, *provided you take a significant role in enhancement, refinement and critical
review*. This guide lists that work. Do it, keep a short log of what you changed and why
(`docs/CHANGELOG_TEAM.md`), and describe it accurately in your transparency declaration.

## 1. Before anything else (both, day 1-2)

- [ ] Read every file in `trustlens/` you own, line by line, until you could rewrite it from memory.
- [ ] Create the GitHub repo and **commit in stages from your own accounts** (e.g. data → models →
      explanations → fairness → app). Do not upload everything in one commit.
- [ ] Run `python -m pytest -q tests` and `streamlit run app/streamlit_app.py` on both laptops.
- [ ] Download your real HMDA state file (see `data/README.md`) and run the CLI on it.

## 2. Student A: model & data

**Own:** `data.py`, `train.py`, `segments.py`, `carbon.py`, app pages *Data*, *Train*, *Segments*.

Refinement tasks (each one is a decision you must make and justify):
- [ ] **Real-data cleaning:** check the column names and values in *your* file against the code.
      Inspect how many rows each step removes. Are the outlier cut-offs (0.5%/99.5%) right for your state?
- [ ] **DTI mapping:** `parse_dti` maps bins to midpoints (e.g. `>60%` → 65). Decide whether that is
      reasonable, or try an ordinal encoding instead, and compare.
- [ ] **Cost ratio:** the default 5:1 cost is an assumption. Find a justification (credit-loss vs
      lost-margin reasoning) or test sensitivity (1, 3, 5, 10) and record how the threshold moves.
- [ ] **Tuning:** run with *Tune XGBoost* on, compare with the default, and record the CO2e difference.
- [ ] **Clustering:** compare K chosen by silhouette with K = 3-5 and with HDBSCAN. Interpret the
      highest-error segment in plain English: who is in it, and why does the model fail there?
- [ ] Add at least two tests of your own (e.g. a hand-made HMDA row that must be filtered out).

## 3. Student B: explanation & fairness

**Own:** `explain.py`, `fairness.py`, `report.py`, `app/ui.py`, app pages *Explain*, *Fairness*,
*Report*, plus deployment.

Refinement tasks:
- [ ] **SHAP on real data:** which features dominate? Is anything surprising? Check two individual
      denied applicants and decide whether the reasons would make sense to a customer.
- [ ] **Method disagreement:** in the cross-check tab, explain *why* any feature ranks very differently
      under SHAP vs permutation importance (hint: correlated features).
- [ ] **Proxy experiment:** run it on real data and interpret the result honestly. A small effect is a
      valid finding too.
- [ ] **Choose and defend a fairness metric:** demographic parity vs equalised odds for *lending*.
      Read Hardt et al. (2016) and Agarwal et al. (2018). Note why ThresholdOptimizer may be unlawful in production.
- [ ] **Stronger in-processing:** `_eg_base_estimator` uses Logistic Regression for speed. Try passing
      the XGBoost model and compare accuracy, fairness and time.
- [ ] **Accessibility review:** check contrast, keyboard navigation and screen-reader text; fix anything weak.
- [ ] **Deploy** to Streamlit Community Cloud and add the link to the README.

## 4. Questions you should both be able to answer in the Q&A

1. Why is the decision threshold not 0.5, and how is it chosen?
2. Why are race, sex and age excluded from the model but used in the audit?
3. What is data leakage, and which HMDA columns would cause it?
4. What does a SHAP value of -0.8 for DTI mean for one applicant? What does "log-odds" mean?
5. Why cluster SHAP values instead of the raw features?
6. What is the four-fifths rule, and what does a disparate impact ratio of 0.78 tell you?
7. Why can demographic parity and equalised odds not usually both be satisfied?
8. Why might a group's approval-rate gap *not* prove discrimination in HMDA data?
9. How does ExponentiatedGradient differ from ThresholdOptimizer?
10. Advantages and disadvantages of running the tool from the CLI vs an IDE vs the web app.
11. How did you use AI tools to build this, what did you change, and where was the AI wrong?

## 5. Ideas if you have spare time

- Add DiCE counterfactuals ("what would need to change for approval?") to the Explain page.
- Compare two states, or 2023 vs 2024, to test whether the audit findings are stable.
- Add a page that lets a user enter a hypothetical applicant and see the decision and reasons.
