# Credit Risk Scorecard on Databricks

An end-to-end credit risk project built on Databricks: raw loan application data goes through a bronze–silver–gold Delta Lake pipeline, a logistic regression model predicts the probability of default (PD), predictions are converted into a points-based credit scorecard with A–E risk bands, and everything is presented in an interactive AI/BI dashboard.

![Dashboard](images/dashboard.png)
![Dashboard2](images/dashboard2.png)
![Dashboard3](images/dashboard3.png)
---

## Problem

Lenders need to decide which applicants are likely to default before approving a loan. The goal of this project is to:

1. Predict each applicant's **probability of default (PD)**
2. Turn that probability into a **credit score** that is easy for business users to read
3. Group applicants into **risk bands (A = safest, E = riskiest)**
4. Explain **why** an applicant is considered risky (reason codes)

## Dataset

[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) (Kaggle), main table `application_train.csv`:

- 307,511 loan applications, 122 columns
- Target: `TARGET = 1` if the client had payment difficulties
- Overall default rate: **8.07%** (imbalanced)

The data is not included in this repo — download it from Kaggle (accepting the competition rules is required).

---

## Architecture

```
application_train.csv
        │
        ▼
┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌────────────────────┐
│   BRONZE     │ ──▶ │   SILVER     │ ──▶ │    GOLD      │ ──▶ │  MODEL + SCORECARD │
│ raw, as-is   │     │ typed, clean │     │ features +   │     │ PD, score, bands,  │
│ + audit cols │     │              │     │ segments     │     │ reason codes       │
└──────────────┘     └──────────────┘     └──────────────┘     └────────────────────┘
                                                                         │
                                                                         ▼
                                                               AI/BI Dashboard
```

| Layer | Notebook | What it does |
|---|---|---|
| Bronze | `01_bronze_ingest` | Loads the raw CSV unchanged (all columns as string) into a Delta table, adds ingestion timestamp and source file |
| Silver | `02_silver_clean` | Detects and casts numeric columns, fixes the `DAYS_EMPLOYED = 365243` placeholder (adds a flag column), removes invalid `CODE_GENDER = XNA` rows, drops columns >60% missing, checks for duplicate IDs |
| Gold | `03_gold_features` | Builds affordability features (credit-to-income, annuity-to-income, credit term, goods-to-credit), age and employment in years, and age/income segments for reporting |
| Model | `04_model_scorecard` | Trains the PD model, logs it to MLflow, builds the scorecard, risk bands and reason codes, writes dashboard tables |

**Tech stack:** Databricks (Free Edition, serverless), PySpark, Delta Lake, Unity Catalog, scikit-learn, MLflow, Databricks SQL, AI/BI Dashboards

---

## Modelling approach

- **Model:** Logistic regression — the industry standard for credit scoring because it is transparent, stable and easy to explain to regulators.
- **No data leakage:** missing-value imputation and scaling are done inside a scikit-learn pipeline fitted on the training data only (75/25 stratified split). Risk band cut-offs are also set using the training data only.
- **Fairness:** gender is intentionally **not** used as a model input. It is kept only to check outcomes across groups.
- **Experiment tracking:** parameters, metrics and the fitted model are logged with MLflow.

### Scorecard scaling

Probabilities are converted to points using standard scorecard scaling:

- **600 points = 50:1 good/bad odds**
- **Every 20 points doubles the odds** (PDO = 20)

`Score = Offset + Factor × ln((1 − PD) / PD)`, where `Factor = 20 / ln(2)` and `Offset = 600 − Factor × ln(50)`

Applicants are then split into five equal-sized risk bands (A–E) by score.

### Reason codes

For a linear model, each feature's contribution to an applicant's risk is `coefficient × (value − training average)`. The three features pushing risk up the most are stored as `REASON_1–3` — similar to the adverse-action reason codes lenders give when declining an application.

---

## Results (test set)

| Metric | Value |
|---|---|
| AUC | **0.75** |
| Gini | **0.49** |
| KS | **0.37** |

### Actual vs predicted default rate by risk band

| Risk band | Actual default % | Predicted default % |
|---|---|---|
| A (safest) | 1.82 | 1.89 |
| B | 3.29 | 3.54 |
| C | 5.50 | 5.55 |
| D | 9.14 | 8.91 |
| E (riskiest) | 19.85 | 19.76 |

**Key takeaways:**

- Default risk rises steadily from band A to E — band E applicants default about **11× more often** than band A.
- Predicted and actual default rates are very close in every band, so the model is **well calibrated**, not just good at ranking.
- External credit bureau scores (`EXT_SOURCE_*`) are the strongest predictors, followed by age, employment length and affordability ratios.

---

## Dashboard

Built with Databricks AI/BI Dashboards. It includes:

- KPIs: total applicants, default rate, average credit score, AUC, Gini, KS
- Actual vs predicted default rate by risk band
- Credit score distribution
- Default rate by age band, income type and education
- Top 10 risk drivers
- Fairness check by gender
- Most common risk reasons among band E applicants

The dashboard definition is in `dashboard/` and can be imported into any Databricks workspace. The SQL behind each chart is in `dashboard/dashboard_queries.sql`.

---

## How to run

1. Sign up for [Databricks Free Edition](https://www.databricks.com/learn/free-edition)
2. In Catalog, create schema `workspace.credit_risk` and a managed volume `raw`
3. Upload `application_train.csv` to the `raw` volume
4. Import the notebooks from `notebooks/` and run them in order: `01` → `02` → `03` → `04`
5. Import the dashboard from `dashboard/` (or recreate it using `dashboard_queries.sql`)

## Repository structure

```
├── notebooks/
│   ├── 01_bronze_ingest.py
│   ├── 02_silver_clean.py
│   ├── 03_gold_features.py
│   └── 04_model_scorecard.py
├── dashboard/
│   ├── Credit Risk Scorecard.lvdash.json
│   └── dashboard_queries.sql
├── images/
│   └── dashboard.png
└── README.md
```

---

## Limitations and next steps

- Uses only the main application table — adding bureau and previous-application history would likely improve the model
- Compare against a gradient boosting model (e.g. XGBoost) as a challenger
- Use Weight of Evidence (WoE) / Information Value (IV) binning for a more traditional scorecard
- Add population stability (PSI) monitoring to detect drift over time
- Schedule the pipeline as a Databricks Job

---

*Built by Siddharth Sangwan*
