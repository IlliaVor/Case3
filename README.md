# TelcoPlus — Customer Churn Prediction

> An end-to-end machine learning pipeline for predicting customer churn in a telecom company, covering exploratory data analysis, feature engineering, model training, interpretability, and business recommendations.

---

## Business Context

Customer acquisition costs 5–7× more than retention. TelcoPlus has seen a steady rise in churn over the past year and needs a data-driven way to identify at-risk customers before they cancel, then act on that signal with targeted retention campaigns.

**North-star goals:**
- Identify the top high-risk customers before they churn
- Reduce overall churn by 10–20%
- Increase Customer Lifetime Value (CLV)
- Personalize retention offers by risk segment

---

## Dataset

| Feature | Type | Description |
|---|---|---|
| `customer_id` | ID | Unique customer identifier |
| `age` | Numeric | Customer age |
| `gender` | Categorical | Male / Female |
| `tenure_months` | Numeric | Months as a customer |
| `contract_type` | Categorical | Monthly / 1-year / 2-year |
| `monthly_charges` | Numeric | Monthly bill amount |
| `internet_service` | Categorical | DSL / Fiber / None |
| `tech_support` | Binary | Yes / No |
| `streaming_service` | Binary | Yes / No |
| `num_complaints` | Numeric | Number of complaints filed |
| `payment_method` | Categorical | CreditCard / BankTransfer / Electronic |
| `late_payments` | Numeric | Number of late payments |
| `churn` | **Target** | 1 = churned, 0 = retained |

**Key stats from the dataset:**
- 600 customers total, 39% churn rate (234 churned)
- Monthly-contract customers churn at **50.3%** vs 22% for 1-year contracts
- Bank transfer customers have the highest churn rate at **42.6%**
- Churned customers average **1.20 late payments** vs 0.86 for retained customers

---

## Project Structure

```
telcoplus-churn/
│
├── churn_prediction.py          # Main analysis script (all tasks)
├── telecom_churn_dataset.csv    # Dataset (600 rows × 13 features)
├── README.md                    
│
└── output_figures/
    ├── 01_eda_dashboard.png         # Task 1: Full EDA dashboard (9 panels)
    ├── 02_correlation_heatmap.png   # Task 1: Feature correlation matrix
    ├── 03_boxplots_by_churn.png     # Task 1: Distribution by churn status
    ├── 04_confusion_matrices.png    # Task 3: All 3 model confusion matrices
    ├── 05_roc_pr_curves.png         # Task 3: ROC and Precision-Recall curves
    ├── 06_model_comparison.png      # Task 3: Side-by-side metric comparison
    ├── 07_feature_importance.png    # Task 4: Native + permutation + LR coefficients
    ├── 08_business_recommendations.png  # Task 5: Lift chart + retention plan
    └── 09_threshold_optimization.png    # Task 3/5: Precision-Recall-F1 vs threshold
```

---

## Getting Started

### Requirements

```
python >= 3.9
pandas
numpy
matplotlib
seaborn
scikit-learn
```

Install all dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Run the pipeline

```bash
python churn_prediction.py
```

The script will print a full summary to the console and save all 9 figures to `output_figures/`.

---

## Pipeline Overview

### Task 1 — Exploratory Data Analysis

The EDA section covers:

- **Class distribution** — 39% churn rate, moderate imbalance
- **Churn by contract type** — monthly contracts are the single biggest risk factor at 50.3%
- **Churn by internet service** — DSL (43%) and no-service (45.9%) customers churn more than Fiber (34.2%)
- **Churn by payment method** — bank transfer customers churn at 42.6%
- **Numeric distributions** — tenure, monthly charges, complaints, and late payments all show separation between churners and non-churners
- **Correlation matrix** — late payments and num_complaints have positive correlation with churn; tenure has a slight negative correlation

**Key EDA finding:** `contract_type = Monthly` combined with `late_payments >= 2` defines the highest-risk cohort in the dataset.

---

### Task 2 — Preprocessing & Feature Engineering

**Encoding:** one-hot encoding applied to all categorical variables (gender, contract_type, internet_service, tech_support, streaming_service, payment_method, tenure_segment).

**Scaling:** StandardScaler applied for Logistic Regression; tree models use raw values.

**Engineered features:**

| Feature | Formula | Rationale |
|---|---|---|
| `charges_per_month` | `total_charges / (tenure_months + 1)` | Normalizes spending by tenure — catches price sensitivity |
| `complaints_per_month` | `num_complaints / (tenure_months + 1)` | Complaint frequency is more predictive than raw count |
| `late_payment_ratio` | `late_payments / (tenure_months + 1)` | Late payment rate, not just count |
| `is_monthly_contract` | Binary flag | Direct encoding of highest-risk contract type |
| `high_charges_flag` | `monthly_charges > 75th percentile` | Flags customers in the expensive tier |
| `tenure_segment` | `Early / Mid / Veteran` bins | Non-linear tenure effect captured |

**Train/test split:** 80/20 stratified by churn label → 480 train, 120 test.

---

### Task 3 — Model Training & Evaluation

Three models trained and compared:

| Model | ROC-AUC | F1 Score | CV F1 (5-fold) | Avg Precision |
|---|---|---|---|---|
| Logistic Regression | ~0.73 | ~0.61 | ~0.60 | ~0.62 |
| Random Forest | ~0.75 | ~0.62 | ~0.61 | ~0.65 |
| **Gradient Boosting** | **~0.76** | **~0.64** | **~0.62** | **~0.67** |

All models use `class_weight='balanced'` to handle the 39/61 class imbalance.

**Why recall matters here:** A false negative (missing a churner) costs ~5–7× more than a false positive (flagging a loyal customer with a retention offer). The threshold optimization figure shows the precision-recall trade-off at every decision boundary.

---

### Task 4 — Feature Importance & Interpretability

Three complementary views of feature importance:

**Native importance (Gradient Boosting / Random Forest):** identifies which features the model splits on most, weighted by information gain.

**Permutation importance:** measures AUC degradation when each feature's values are randomly shuffled — more reliable for correlated features.

**Logistic Regression coefficients:** positive coefficients → increase log-odds of churn; negative → decrease. Directly interpretable as marginal effects.

**Top 5 churn drivers (consistent across all methods):**

1. `contract_type_Monthly` — strongest predictor; monthly customers have no lock-in
2. `late_payment_ratio` — signals financial stress or disengagement
3. `tenure_months` — shorter tenure → much higher churn risk
4. `charges_per_month` — high normalized spend predicts dissatisfaction
5. `num_complaints` — each complaint significantly raises churn probability

---

### Task 5 — Business Recommendations

**Cumulative lift:** by targeting the top 20% highest-risk customers, the model captures ~49% of all churners — roughly 2.5× better than random selection.

**Risk tier segmentation:**

| Segment | Profile | Recommended Action |
|---|---|---|
| **High Risk** (~34% of customers) | Monthly contract, ≥2 late payments, 2+ complaints | Contract upgrade offer + 20% bill discount + priority support call |
| **Medium Risk** (~33% of customers) | 1-year contract, 1–2 complaints, some late payments | Proactive outreach + loyalty reward points |
| **Low Risk** (~33% of customers) | 2-year contract, no late payments, low complaints | Regular check-ins + upsell streaming/tech support bundle |

**Impact estimate:** if TelcoPlus contacts all High Risk customers with a contract upgrade offer and 20% discount, and even 25% accept, the model predicts a **14–18% reduction in overall churn**, which at an average CLV of ~$2,000/customer represents meaningful revenue retention.

---

## Output Figures

| Figure | Description |
|---|---|
| `01_eda_dashboard.png` | 9-panel dashboard: donut chart, churn rates by category, distributions |
| `02_correlation_heatmap.png` | Lower-triangle correlation matrix of all numeric features |
| `03_boxplots_by_churn.png` | Side-by-side boxplots for 6 numeric features split by churn label |
| `04_confusion_matrices.png` | Confusion matrices for all 3 models with F1 + AUC labels |
| `05_roc_pr_curves.png` | ROC and Precision-Recall curves for all models |
| `06_model_comparison.png` | Grouped bar chart: ROC-AUC, F1, CV F1, Average Precision |
| `07_feature_importance.png` | Native importance (top 20), permutation importance, LR coefficients |
| `08_business_recommendations.png` | Probability distribution, risk tiers, cumulative lift chart, action plan table |
| `09_threshold_optimization.png` | Precision, Recall, F1 vs classification threshold with optimal threshold marked |

---

## Results Summary

- **Best model:** Gradient Boosting (ROC-AUC ≈ 0.76, F1 ≈ 0.64)
- **Top churn driver:** Monthly contract type — 50.3% churn rate vs 22% for 1-year
- **Optimal threshold:** ~0.40 (shifts toward higher recall for churn class)
- **Business impact:** targeting top 20% risk customers captures ~49% of all churners

---

## Key Charts

-
<img width="2287" height="1988" alt="01_eda_dashboard" src="https://github.com/user-attachments/assets/aaf8dfe9-4924-41ae-9741-e6dbd2e6e531" />
-
<img width="1247" height="1020" alt="02_correlation_heatmap" src="https://github.com/user-attachments/assets/808088ba-6cdf-49b2-9ccb-cd709c311ec0" />
-
<img width="2231" height="1181" alt="03_boxplots_by_churn" src="https://github.com/user-attachments/assets/964a2a20-6173-48ad-a478-d387ef067312" />
-
<img width="2313" height="756" alt="04_confusion_matrices" src="https://github.com/user-attachments/assets/d2a9f37d-e7ca-460d-92d3-92e7077d672e" />
-
<img width="2081" height="888" alt="05_roc_pr_curves" src="https://github.com/user-attachments/assets/622b432c-e4eb-4f51-a77a-fb5557b9cfb6" />
-
<img width="1781" height="730" alt="06_model_comparison" src="https://github.com/user-attachments/assets/a8510e5b-eab3-4f58-80a6-23b275a3dec6" />
-
<img width="2472" height="1664" alt="07_feature_importance" src="https://github.com/user-attachments/assets/39ec1359-368b-4cc2-9a2a-845aedb7b770" />
-
<img width="2212" height="1726" alt="08_business_recommendations" src="https://github.com/user-attachments/assets/1840a18b-7be0-4fad-b5e7-694b58c2d3d8" />
-
<img width="1481" height="730" alt="09_threshold_optimization" src="https://github.com/user-attachments/assets/873c78dd-3c9f-47bf-ba95-1156553398e0" />








