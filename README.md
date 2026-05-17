# Stepping Stones — Secured Consumer Lending Platform

> **Project context:** Built at **MBK Solutions Pvt Ltd** for client **Stepping Stones**, a lender focused on collateral-backed consumer credit for subprime borrowers.  
> **My role:** Associate AI Engineer — owned the end-to-end ML pipeline (data extraction, cleaning, EDA, training, tuning, model serving).  
> **About this repo:** A portfolio-friendly prototype version of the production system, set up by my brother [@ashkurapati](https://github.com/ashkurapati) so I could showcase the work on my GitHub. Shared with appropriate permissions.

---

## What the system does

An end-to-end machine learning platform for **Probability of Default (PD)** modelling. The system replaces manual risk rules with a LightGBM model trained on 1.33 million real-world LendingClub loans, and exposes it through a live web application that computes collateral requirements, interest rates, and repayment schedules in real time.

**Live demo:** https://steppingstones-q6q3.onrender.com

---

## Problem statement

Traditional credit scoring excludes a large segment of subprime borrowers. Stepping Stones uses collateral-backed lending to serve this population, but needed a reliable way to estimate default risk so it could price collateral requirements accurately and fairly — within ECOA / Fair Housing Act constraints.

---

## My contributions

As the Associate AI Engineer on the project, I owned the full ML pipeline:

- **Data extraction & target construction** — filtered 2.26M raw LendingClub rows to 1.33M loans with confirmed outcomes; built the binary default target
- **Data cleaning & feature engineering** — domain-driven null handling (e.g. `mths_since_*` → 999 sentinel), ordinal/one-hot encoding for grade, home ownership, and purpose; produced a 76-column fully numeric training set
- **Exploratory data analysis** — generated 9 charts; surfaced monotonic default behaviour across `grade` (A: 6.6% → G: 51.2%) and the 60- vs 36-month term gap
- **Model training & evaluation** — stratified 80/20 split, LightGBM with `class_weight='balanced'`; achieved AUC **0.7374** and KS **0.3474** vs logistic baseline (0.6324)
- **Hyperparameter tuning** — RandomizedSearchCV over 20 combinations; chose to keep baseline when tuned AUC underperformed
- **Model serving** — wired the saved model into a FastAPI backend serving real-time PD scores
- **Credit risk business logic** — implemented the collateral formula, interest rate calculation, and guarantor buffer rules

My brother [@ashkurapati](https://github.com/ashkurapati) set up this prototype version (containerisation, deployment configs, and the demo web frontend) so the project could be presented cleanly on my GitHub portfolio. Credit to him for that work.

---

## Tech stack

`Python` · `LightGBM` · `scikit-learn` · `pandas` · `FastAPI` · `Docker` · `HTML/CSS/JavaScript` · `Render`

Training was run on the Darwin HPC cluster via SLURM.

---

## Repository structure
## Repository Structure

```
secured-consumer-lending-platform/
│
├── peek_columns.py          # Step 0: Validates columns present in loan.csv
├── data_extraction.py       # Step 1: Extracts 63 columns, creates binary target
├── data_cleaning.py         # Step 2: Imputes nulls, encodes categoricals
├── eda.py                   # Step 3: Exploratory data analysis (9 charts)
├── split_data.py            # Step 4: Stratified 80/20 train/test split
├── train_model.py           # Step 5: Trains LightGBM PD model, saves model.pkl
├── tune_model.py            # Step 6: Hyperparameter tuning via RandomizedSearchCV
├── count.py                 # Utility: default rate breakdown by home ownership
│
├── model.pkl                # Trained LightGBM model (AUC 0.7374)
│
├── eda_charts/              # Generated EDA visualisations (9 PNG files)
│
├── website/
│   ├── api.py               # FastAPI backend - loads model, serves predictions
│   ├── index.html           # Multi-step loan application frontend
│   ├── script.js            # Form logic, validation, API calls
│   └── style.css            # Styling
│
├── stepping_stones_app.py   # Initial beta Streamlit prototype
│
├── requirements.txt         # Pinned Python dependencies
├── run.py                   # Single entry point - starts the API from project root
├── Dockerfile               # Docker image definition
├── docker-compose.yml       # Docker Compose configuration
├── Procfile                 # Render deployment start command
└── runtime.txt              # Python version pin for Render
```

---

---

## Dataset

- **Source:** LendingClub loan data (`loan.csv`) — 2.26M rows, 145 columns
- **After filtering:** 1,328,284 rows with confirmed loan outcomes
- **Target variable:** `default` — binary (0 = Fully Paid, 1 = Defaulted)
- **Class distribution:** 78.6% paid off / 21.4% defaulted
- **Features used:** 74 columns covering delinquency signals, borrower profile, loan details, and credit utilisation

**Fair lending compliance:** Geographic columns (ZIP code, state, MSA) were excluded per ECOA and Fair Housing Act requirements. Post-origination columns (debt settlement, hardship flags, recoveries) were excluded to prevent data leakage.

---

## ML pipeline

### Step 1 — Data extraction
- Memory-efficient load via `usecols` (~650MB vs 2.9GB full load)
- Dropped ambiguous statuses: `Current`, `In Grace Period`, `Late (16–30 days)`
- Output: `clean_loanstats.csv` — 1,328,284 rows × 63 columns

### Step 2 — Data cleaning
- `mths_since_*` columns: null → `999` (event never occurred — domain signal)
- Thin credit file columns: null → `0`
- `emp_length`: unknown → `-1` (sentinel, distinct from 0 years)
- `earliest_cr_line` → `credit_history_months` from reference date 2018-01-01
- `grade`: ordinal A=1 → G=7
- `home_ownership`: ordinal OWN=4, MORTGAGE=3, RENT=2, OTHER=1
- `purpose`: one-hot → 14 columns
- Output: 1,328,284 rows × 76 columns, zero nulls, all numeric

### Step 3 — EDA
9 charts, key findings:
- `grade` shows monotonic default increase: A (6.6%) → G (51.2%)
- `int_rate` and `sub_grade` are the strongest predictors
- 60-month loans default at 2× the rate of 36-month loans
- Small business loans have the highest default rate by purpose

### Step 4 — Train/test split
Stratified 80/20 — preserves the 78/22 class ratio. Train: 1,062,627 rows. Test: 265,657 rows.

### Step 5 — Model training

| Model | AUC | KS |
|---|---|---|
| Logistic Regression (baseline) | 0.6324 | — |
| **LightGBM** | **0.7374** | **0.3474** |

Class imbalance handled with `class_weight='balanced'`. Best model saved as `model.pkl`.

### Step 6 — Hyperparameter tuning
RandomizedSearchCV — 20 combinations on a 200K sample. Tuned AUC: 0.7332 < baseline 0.7374 → baseline kept.

---

## Why LightGBM

- **Tabular financial data** — tree models consistently outperform neural networks on structured features
- **Legal explainability** — ECOA / CFPB requires lenders to explain denial reasons; LightGBM provides feature importance and SHAP values, neural networks do not
- **Fast inference** — no GPU required at prediction time

---

## Credit risk business logic

### Probability of Default
The model outputs PD ∈ [0, 1] for each applicant. Credit score is mapped to an internal interest rate which serves as the primary risk signal.

### Collateral Formula
```
Collateral = (PD × LGD × Loan Amount) + (Buffer % × Loan Amount)
```

**LGD = 0.70** (industry standard for unsecured micro personal loans — assumes 30 cents recovery per dollar on default).

**Guarantor buffers:**

| Relationship | Buffer |
|---|---|
| Spouse / Partner | 5% |
| Family Member | 10% |
| Friend | 15% |
| No Guarantor | 25% |

**Zero collateral rule:** waived if credit score > 700 AND DTI < 40% AND credit history ≥ 2 years.  
**High risk rule:** PD > 0.80 or credit score < 500 → 100% collateral.

### Interest rate
Range: 12%–16% p.a. Formula: `rate = 12% + (PD × 4%)`, rounded to nearest 0.5%.

### Loan parameters
- Amount: $200–$5,000
- Term: 12, 18, 24, 36, or 48 months

---

## Web application

A four-step loan application — HTML/CSS/JS frontend, FastAPI backend.

1. **Personal details** — name, DOB (18+), home ownership, employment length
2. **Financial profile** — income, credit score, monthly debt, revolving credit, delinquency history
3. **Guarantor** — optional co-signer with relationship type
4. **Decision** — instant approval with interest rate, collateral required, monthly payment, full amortisation schedule — or rejection with reason

**Live demo:** https://steppingstones-q6q3.onrender.com

---

## Running locally

### Option 1 — Python
```bash
pip install -r requirements.txt
python run.py
```
Open `http://localhost:8000`.

### Option 2 — Docker
```bash
docker-compose up --build   # first time
docker-compose up           # subsequent runs
```

---

## Fair lending compliance

- No geographic features (ZIP, state, MSA)
- No race, gender, age, or national origin proxies
- No post-origination features (data leakage prevention)
- Model explainability via LightGBM feature importance satisfies ECOA adverse action notice requirements

---

## Credits

- **Project owner / built at:** MBK Solutions Pvt Ltd
- **Client:** Stepping Stones
- **My role:** Associate AI Engineer — full ML pipeline (this work)
- **Portfolio prototype setup:** [@ashkurapati](https://github.com/ashkurapati)
- **Dataset:** LendingClub public loan data (Kaggle)

---

## License

Apache License 2.0. See [LICENSE](LICENSE).
