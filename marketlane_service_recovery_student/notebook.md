# MarketLane Service Recovery — Analysis Notebook

**Purpose:** A step-by-step explanation of the business problem, data analysis, prediction, features, model, results, residuals, charts, and table relationships. This report reflects the executed analysis of the synthetic MarketLane dataset.

> **Model execution note:** This runtime did not have statsmodels installed. The saved results were produced by a Newton maximum-likelihood fallback. The assignment asks specifically for statsmodels.Logit(...).fit(method="newton"); rerun the model section with statsmodels before stating that the required implementation was executed.

## 1. Business problem

MarketLane is an online retailer. The service team has capacity for up to **900 outreach attempts per month**, at an assumed **INR 300 per attempt**. It wants a useful way to prioritize customers for review at the beginning of each month.

**Prediction question:** At 00:00 on the first day of a month, how likely is each already-registered customer to place at least one order in that month that will eventually be delivered?

The model estimates **purchase propensity**. It does not estimate whether outreach changes the customer's purchase probability. Historical outreach was targeted rather than randomized, so observed purchase rates for contacted and non-contacted customers do not establish a causal effect.

## 2. Proposed solution

1. Inspect and validate the linked data tables.
2. Define an eligible customer-month and a retrospective purchase target.
3. Build every eligible customer-month, including months with no purchase.
4. Construct historical features using only events known before month start.
5. Assess candidate features with training-period cohort summaries and tests.
6. Fit logistic regression and compare its ranking with a transparent rule on a later holdout.

The output is a candidate **review-priority score**, not an automatic contact decision or a deployment-ready system.

## 3. Data and basic EDA

The data pack has **10 linked tables and 401,508 source rows**.

| Table | Rows | Grain / key | Main quality note |
|---|---:|---|---|
| Customers | 5,200 | One customer / customer_id | No missing values reported |
| Orders | 48,680 | One order attempt / order_id | Final status is retrospective |
| Order items | 104,246 | One order line / order_item_id | Aggregate before order joins |
| Deliveries | 48,680 | One order delivery / order_id | 1,996 cancellations have expected delivery nulls |
| App sessions | 149,218 raw | One session / session_id | 372 duplicate-ingestion rows; deduplicated |
| Support tickets | 5,328 | One case / ticket_id | 677 unresolved cases have no resolved_at |
| Customer feedback | 29,012 | One submitted rating / feedback_id | Ratings only for customers who submit feedback |
| Service outreach | 10,656 | One attempt / outreach_id | Contact selection is observational |
| Products | 480 | One SKU / sku | Catalog reference table |
| Warehouses | 8 | One warehouse / warehouse_id | Fulfilment reference table |

Main foreign keys passed: order-to-customer, order-to-warehouse, item-to-order, and item-to-product. Each order has one delivery row. Duplicate sessions were removed using session_id.

**Join rule:** aggregate order-item line totals by order_id before joining to orders. Otherwise multi-item orders can be counted more than once.

Across 48,680 attempts, final statuses were **45,387 DELIVERED**, **1,996 CANCELLED**, and **1,297 RETURNED**. Merchandise line totals were **INR 120,854,969.03**, excluding shipping.

```mermaid
xychart-beta
    title "Quarterly delivered orders"
    x-axis ["2024 Q1","2024 Q2","2024 Q3","2024 Q4","2025 Q1","2025 Q2","2025 Q3","2025 Q4"]
    y-axis "Delivered orders" 0 --> 10000
    bar [2065,3351,4590,6739,5610,6418,7309,9305]
```

Delivered order volume rose over the period, with the highest quarter in 2025 Q4. Oct-Dec activity is seasonally higher in this dataset.

Null delivery dates for cancellations and null resolution dates for still-open tickets are expected. Some session device/source metadata is missing. Final order/ticket statuses are hindsight and must not leak into earlier features.

## 4. Prediction level, label, and cutoff

The prediction grain is **one eligible customer x one month**, matching the team's monthly decision.

- **Eligibility:** registration strictly before the first instant of the month.
- **Prediction timestamp:** 00:00 on day 1.
- **purchased:** 1 if an order placed in the month eventually has final status DELIVERED; otherwise 0.
- **purchase_frequency:** count of qualifying delivered orders.
- **purchase_amount:** sum of qualifying order line totals in INR; shipping excluded.
- **Leakage rule:** each feature event and any final status it depends on must be observable strictly before cutoff.

Labels resolve retrospectively. Current-month outcomes describe what happened, but are never that month's predictors.

## 5. November-December 2024 comparison

| Buyer group | Customers |
|---|---:|
| Purchased in both months | 743 |
| December purchaser, not November | 881 |
| November purchaser, not December | 866 |
| November purchasers total | 1,609 |
| December purchasers total | 1,624 |

A December-only purchaser may be new, irregular, or returning. One inactive month is not a dependable churn definition. Of orders placed in November, 431 were delivered after November; for December, 401 were delivered after December. Target month is determined by placed_at, while later deliveries cannot be known at the earlier month-start cutoff.

## 6. Customer journey and service outreach

A synthetic customer journey was traced through registration, sessions, orders/items, delivery, tickets, ratings, and outreach. This verifies joins and makes the event-timing rule concrete: a later delivery, ticket resolution, rating, or contact result was not available before it happened.

Outreach reached **791 attempts in December 2025**, costing **INR 237,300** or 87.9% of the 900-attempt monthly capacity. Full monthly capacity would cost INR 270,000.

Contacted and non-contacted purchase rates are descriptive. Staff targeted customers using prior issues, so those groups differ before contact. Their outcomes cannot prove that outreach caused a purchase.

## 7. Hypotheses and rule baseline

Candidate signals included prior delivered-order frequency, recent sales, purchase recency, delivery delays, open support cases, app sessions/cart activity, feedback ratings, and prior contact history.

**Simple rule baseline:** rank by recent delivery problems, open tickets, purchase recency/inactivity, and app engagement as a tie-breaker; select up to 900. This is a benchmark, not a proven intervention.

## 8. Customer-month dataset

The dataset covers July 2024 through December 2025 and retains zero-purchase rows.

- **79,470** eligible customer-months over 18 months.
- **29,261** purchasing customer-months (**36.8%**).
- **39,688** eligible delivered orders after applying the registration rule.
- 283 qualifying source orders were excluded because the customer was not yet eligible at that month start.
- No duplicate customer-month keys.
- Train: July 2024-September 2025 (**63,870 rows**).
- Holdout: October-December 2025 (**15,600 rows**).

```mermaid
xychart-beta
    title "Eligible customer-month purchase rate by quarter"
    x-axis ["2024 Q3","2024 Q4","2025 Q1","2025 Q2","2025 Q3","2025 Q4"]
    y-axis "Purchase rate (%)" 0 --> 50
    line [34.4,40.6,33.2,34.1,35.9,41.9]
```

Quarterly rates are buyers divided by eligible customer-months. Population size also grows as new customers register.

## 9. Feature engineering

Features summarize only history available before each month start. Event counts and sales are zero when no prior event exists. Averages and recency are missing when no valid history exists; training-only medians impute model inputs.

| Family | Example feature | Lookback and availability |
|---|---|---|
| Purchase | Delivered order counts and sales | Prior 3/6 months; placed and status-updated before cutoff |
| Purchase | Average basket / days since last purchase | Prior history; order known delivered before cutoff |
| Fulfilment | Recent late delivery count, average lateness | delivered_at before cutoff |
| Support | Ticket count | opened_at before cutoff |
| Support | Open-ticket count as of cutoff | Opened before cutoff and unresolved at cutoff |
| Engagement | Sessions and cart additions | Prior month; started_at before cutoff; sessions deduplicated |
| Feedback | Mean prior rating | submitted_at before cutoff |
| Outreach | Prior contact count | contacted_at before cutoff |

Leakage checks verified unique customer-months, correct month cutoffs, and sampled historical session and delivered-order counts. Purchase history requires both placed_at and status_updated_at before cutoff. Future events are excluded.

## 10. Cohorts and significance tests

Training-period cohorts show denominators and compare purchase rate, frequency, and amount. Purchase rate rose from about **36.5%** in the lowest nonzero prior-sales quartile to **43.4%** in the highest; the no-prior-sales group was about **29.4%**.

| Test | Null hypothesis | Result | Meaning |
|---|---|---|---|
| Chi-square | Purchase is independent of prior-six-month delivered-order group | chi-square = 1,049.42, df = 4, p = 6.97e-226 | Strong association; not causal |
| One-way ANOVA | Mean prior-three-month sales equal for next-month buyers and non-buyers | F = 137.83, p = 8.96e-32, eta-squared = 0.0034 | Detectable but small effect; sales are skewed and zero-heavy |

Repeated customer-months, confounding, selective feedback, multiple comparisons, and test assumptions limit interpretation. Feature selection uses training period data, not the holdout.

## 11. Model and prediction results

### Model

The assignment asks for **binary logistic regression by maximum likelihood using Newton's method**. It predicts purchased (0/1), not sales amount or outreach uplift.

Eight standardized predictors were used: delivered orders in prior 6 months, sales in prior 3 months, days since last delivered order, recent late deliveries, open tickets at cutoff, prior-month sessions, mean prior rating, and prior outreach attempts. Missing-value medians, means, and standard deviations are learned using training rows only.

### Coefficients from the executed fallback run

Predictors are standardized. A coefficient is the change in log-odds for a one-standard-deviation increase, holding other included features fixed.

| Predictor | Coefficient | Wald p-value | Interpretation |
|---|---:|---:|---|
| Prior-six-month delivered orders | +0.128 | <0.001 | Positive purchase-history association |
| Prior-three-month sales | +0.044 | <0.001 | Small positive association |
| Days since last delivered order | -0.110 | <0.001 | Longer inactivity associates with lower odds |
| Recent late deliveries | -0.019 | 0.159 | No clear independent signal after controls |
| Open tickets at cutoff | -0.024 | 0.008 | Small negative conditional association |
| Prior-month sessions | +0.168 | <0.001 | Strongest positive coefficient here |
| Mean prior rating | +0.063 | <0.001 | Positive; ratings are selectively observed |
| Prior outreach | +0.018 | 0.026 | Process selection association, not causal effect |

Likelihood-ratio statistic: **1,180.41**, df = 8, p = 1.64e-249. Logistic regression uses a likelihood-ratio test, not the OLS overall F-test.

### Holdout metrics

| Metric | Result |
|---|---:|
| ROC-AUC | 0.586 |
| Confusion matrix at threshold 0.5 (TN, FP, FN, TP) | 8,829; 234; 6,159; 378 |
| Precision | 0.618 |
| Recall | 0.058 |
| Actual holdout purchase rate | 0.419 |

AUC is modest. At a 0.5 threshold the model has relatively high precision but low recall, so it misses many buyers. A ranking is more relevant when contact capacity is limited.

Across the pooled three-month holdout, the top 900 model-ranked rows had 60.1% purchase rate, versus 51.8% for the rule ranking and 41.9% overall. This is preliminary: compare top 900 **within each month** for a valid monthly operating evaluation.

```mermaid
xychart-beta
    title "Outreach attempts per quarter; 2700 attempts is quarterly capacity"
    x-axis ["2024 Q1","2024 Q2","2024 Q3","2024 Q4","2025 Q1","2025 Q2","2025 Q3","2025 Q4"]
    y-axis "Attempts" 0 --> 2700
    bar [265,734,1011,1408,1831,1627,1720,2060]
```

```mermaid
xychart-beta
    title "Holdout purchase rate by predicted-score band"
    x-axis ["1","2","3","4","5","6","7","8","9","10"]
    y-axis "Purchase rate (%)" 0 --> 65
    line [30.6,34.4,39.9,38.5,39.0,37.8,43.2,46.0,51.8,57.8]
```

```mermaid
xychart-beta
    title "Pooled holdout top-900 purchase rate"
    x-axis ["Overall","Rule top 900","Model top 900"]
    y-axis "Purchase rate (%)" 0 --> 70
    bar [41.9,51.8,60.1]
```

## 12. Residuals and calibration

For a binary logistic model, the raw residual is actual outcome minus predicted probability (y - p). Positive residuals mean the model assigned too little probability to an observed buyer; negative residuals mean it assigned too much. Pearson and deviance residuals are also diagnostic tools; logistic residuals are not continuous-value regression errors.

| Holdout diagnostic | Result |
|---|---:|
| Mean predicted probability | 0.356 |
| Actual purchase rate | 0.419 |
| Mean raw residual (y - p) | +0.063 |
| Raw residual standard deviation | 0.487 |
| Brier score (mean squared raw residual) | 0.242 |
| Pearson residual mean / standard deviation | 0.132 / 1.031 |
| Deviance residual mean / standard deviation | 0.058 / 1.162 |

The model underpredicts the overall holdout purchase rate. It has some ranking information, but its probabilities should not be treated as calibrated individual probabilities without more validation.

## 13. Entity relationship diagram

```mermaid
erDiagram
    CUSTOMERS ||--o{ ORDERS : places
    WAREHOUSES ||--o{ ORDERS : fulfills
    ORDERS ||--|{ ORDER_ITEMS : contains
    PRODUCTS ||--o{ ORDER_ITEMS : identifies
    ORDERS ||--o| DELIVERIES : has
    ORDERS ||--o{ SUPPORT_TICKETS : relates_to
    ORDERS ||--o| CUSTOMER_FEEDBACK : receives
    CUSTOMERS ||--o{ APP_SESSIONS : uses
    CUSTOMERS ||--o{ SERVICE_OUTREACH : receives
```

Aggregate order lines before joining to orders. Deduplicate sessions. Keep service, feedback, and outreach as timestamped events so features can be reconstructed as of each cutoff.

## 14. Conclusion and recommendation

The project builds the required customer-month population and uses prior-only history. Purchase history and engagement show useful associations. Holdout AUC is modest, recall at 0.5 is low, and scores underpredict the overall purchase rate. Pooled top-900 ranking looks promising relative to the rule but must be evaluated separately each month.

**Recommendation:** present this as an offline feasibility study and candidate review-priority score. Do not claim outreach causes purchases or that the model is deployment-ready. Before final submission, rerun using the required statsmodels Logit implementation and verify its outputs.

## Project deliverables

- starter_notebook.ipynb — executable analysis.
- customer_month_features.csv — customer-month data, features, targets, and split.
- feature_dictionary.csv — feature family, lookback, and availability.
- ER_diagram.md — relationship summary.
- business_summary.md — short business summary.

### Five Q&A points

1. Customer x month matches the monthly decision.
2. Labels resolve later; features must be known before month start.
3. Logistic regression predicts propensity, not outreach uplift.
4. Holdout AUC is modest; rank at monthly capacity rather than default threshold.
5. Historic outreach comparisons are not causal.
