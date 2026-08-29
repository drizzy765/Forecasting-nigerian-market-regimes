# 📓 Quantitative Research Notes & Methodology Log

> **Project:** Forecasting Nigerian Market Regimes  
> **Author:** Quantitative Research Intern _(Reviewed & Mentored by Senior Quant Researcher)_  
> **Framework:** CRISP-DM & Advances in Financial Machine Learning

---

## 1. Phase 1 — Business & Macro-Economic Understanding

### 1.1 The Structural Regime Framework

In frontier economies like Nigeria, asset returns are driven by oil shocks, currency volatility, and monetary policy cycles. We formalize market dynamics into three mutually exclusive regimes:

| Regime ID | Regime Name                      | Economic & Market Conditions                                              | Asset Allocation Bias                | Quantitative Triggers                                                  |
| :-------: | :------------------------------- | :------------------------------------------------------------------------ | :----------------------------------- | :--------------------------------------------------------------------- |
|   **0**   | **Expansion / Bull**             | Positive equity momentum, moderate volatility, stable FX parallel spread. | **Equities Overweight / Risk-On**    | $R_{63d} > 0$ and No Tail Shock                                        |
|   **1**   | **Stagflation / Bear**           | Negative/flat real equity returns, high inflation, monetary tightening.   | **Fixed Income / Sovereign T-Bills** | $R_{63d} \le 0$ and No Tail Shock                                      |
|   **2**   | **Liquidity / Volatility Shock** | Extreme FX parallel premium, crude oil plunge, panic volatility.          | **USD Hedging / Cash Preservation**  | FX Spread $\ge 25\%$, Oil $\le -20\%$, or Vol $\ge 85^{\text{th}}$ Pct |

---

### 1.2 Ground-Truth Classification Mechanics (Priority Queue)

In supervised learning for market regimes, ground truth labels ($y$) must be constructed via strict economic priority:

1. **Priority 1 (Tail Risk Check):** Check for systemic crises first. If the parallel FX spread blows out or crude collapses, the state is immediately assigned to **Regime 2 (Shock)** regardless of equity return.
2. **Priority 2 (Trend Direction):** If macro conditions are stable, assign **Regime 0 (Bull)** if $R_{63d} > 0$, else **Regime 1 (Bear)**.

```
                    ┌───────────────────────────────┐
                    │  Inspect Macro/Market State   │
                    └───────────────┬───────────────┘
                                    │
          ┌─────────────────────────┴─────────────────────────┐
          ▼                                                   ▼
┌──────────────────────────────────────┐            ┌───────────────────┐
│ Any Crisis Condition Triggered?      │ ─── YES ──►│ Regime 2 (Shock)  │
│ • Parallel FX Spread ≥ 25%           │            └───────────────────┘
│ • Brent Oil Drawdown ≤ -20%          │
│ • Volatility Percentile ≥ 85%        │
└──────────────────┬───────────────────┘
                   │ NO
          ┌────────┴────────┐
          ▼                 ▼
┌──────────────────┐ ┌──────────────────┐
│ Return_63d > 0   │ │ Return_63d ≤ 0   │
│ Regime 0 (Bull)  │ │ Regime 1 (Bear)  │
└──────────────────┘ └──────────────────┘
```

---

### 1.3 Point-in-Time Publication Lag Guard (Anti Look-Ahead Bias)

Economic indicators are reported with structural publication delays (e.g., Nigerian CPI for month $T$ is published by the NBS mid-way through month $T+1$).

$$\text{Available Macro Date} = \text{Decision Date} - \Delta t_{\text{lag}} \quad (\text{where } \Delta t_{\text{lag}} = 30 \text{ calendar days})$$

- **Look-Ahead Leakage:** Using unlagged macro data gives the model an artificial "time machine", creating inflated backtests that fail in production.
- **Point-in-Time Constraint:** A trading decision executed on `2024-06-30` is strictly restricted to macro data published on or before `2024-05-31`.

---

## 2. Quantitative Evaluation & The Class Imbalance Paradox

### 2.1 The Simulation Benchmark (1,000 Trading Days)

Under historical emerging market distributions:

- **Regime 0 (Bull):** $600\text{ days } (60\%)$
- **Regime 1 (Bear):** $300\text{ days } (30\%)$
- **Regime 2 (Liquidity Shock):** $100\text{ days } (10\%)$

#### Confusion Matrix of a "Lazy" Model (Predicts Only 0 and 1):

| Actual \ Predicted             | Predicted Regime 0 (Bull) | Predicted Regime 1 (Bear) | Predicted Regime 2 (Shock) | Class Recall ($\text{Recall}_k$) |
| :----------------------------- | :-----------------------: | :-----------------------: | :------------------------: | :------------------------------: |
| **Actual Regime 0 (600 days)** |            600            |             0             |             0              |            **100.0%**            |
| **Actual Regime 1 (300 days)** |            50             |            250            |             0              |            **83.33%**            |
| **Actual Regime 2 (100 days)** |            20             |            80             |           **0**            |   **0.0% (Total Blind Spot)**    |

---

### 2.2 Mathematical Formulation of Metrics

#### 1. Raw Accuracy (Misleading Metric in Finance)

$$\text{Accuracy} = \frac{\sum_{k=1}^K TP_k}{N} = \frac{600 + 250 + 0}{1000} = \mathbf{85.00\%}$$

> **Diagnostic:** Raw accuracy is dominated by the frequent majority classes ($90\%$ of days). It conceals the complete inability to detect crises.

#### 2. Balanced Accuracy (The Quant Benchmark)

$$\text{Balanced Accuracy} = \frac{1}{K} \sum_{k=1}^K \text{Recall}_k = \frac{\text{Recall}_0 + \text{Recall}_1 + \text{Recall}_2}{3} = \frac{1.0 + 0.8333 + 0.0}{3} = \mathbf{61.11\%}$$

> **Diagnostic:** Gives equal importance to all market regimes. Because $\text{Recall}_2 = 0.0$, the score drops sharply, exposing severe risk vulnerability.

#### 3. Macro F1-Score (Harmonic Mean of Precision & Recall)

$$F1_k = 2 \cdot \frac{\text{Precision}_k \cdot \text{Recall}_k}{\text{Precision}_k + \text{Recall}_k}$$
$$\text{Macro F1} = \frac{1}{K} \sum_{k=1}^K F1_k = \frac{0.8955 + 0.7576 + 0.0}{3} = \mathbf{55.10\%} \text{ (or } 57.64\% \text{ sample run)}$$

> **Diagnostic:** Severely penalizes any class with near-zero precision or recall.

#### 4. Brier Score & Probability Calibration (Continuous Reliability)

$$\text{Brier Score} = \frac{1}{N} \sum_{t=1}^N \sum_{k=1}^K \left( P(y_t = k) - \mathbb{I}(y_t = k) \right)^2$$

> **Diagnostic:** Measures how closely predicted probabilities $P(y_t = k) \in [0, 1]$ match true binary outcomes $\mathbb{I}$. Lower scores indicate superior probability calibration.

---

### 2.3 Portfolio PnL Consequences: "Picking Up Nickels in Front of a Steamroller"

```
Portfolio Equity
 ▲
 │               Steady small gains (+0.5%/mo)
 │             ↗──────────────────────────────┐
 │           ↗                                │
 │         ↗                                  │   Regime 2 (Shock) Triggered:
 │       ↗                                    │     • Crude Oil: -30%
 │     ↗                                      │     • FX Spread: +40% (Devaluation)
 │   ↗                                        │     • Zero hedges in place
 │ ↗                                          ▼
 └────────────────────────────────────────────► Drawdown: -45% (Fund Destroyed)
```

---

## 3. Core Quantitative Principles for Production

### Principle 1: Asymmetric Financial Loss Functions

In statistical ML, Type I (False Positive) and Type II (False Negative) errors are treated symmetrically. In quantitative trading, **missing a regime shift (False Negative on Regime 2) leads to unhedged portfolio liquidation.**

### Principle 2: Cost-Sensitive Learning & Sample Weighting (Phase 4 Directive)

Standard cross-entropy loss will be biased toward majority classes. In Phase 4, we enforce class-frequency inverse sample weighting:
$$w_k = \frac{N}{K \cdot N_k}$$
Where $N$ is total sample count, $K=3$ classes, and $N_k$ is the count of class $k$.

### Principle 3: Probabilistic Risk Budgeting (Brier Calibration)

Risk managers do not wait for $P(\text{Shock}) > 50\%$ before hedging. If calibrated risk probability exceeds $20\%$, capital allocation to equities must be scaled down dynamically:
$$w_{\text{equity}} = \max\Big(0, \; 1 - \frac{P(\text{Shock})}{0.50}\Big)$$

---

## 4. Multi-Phase Research Progress Tracker

| Phase  | Description                            | Key Deliverable                                            |     Status     |
| :----: | :------------------------------------- | :--------------------------------------------------------- | :------------: |
| **01** | **Business & Domain Understanding**    | Regime definitions, threshold configs, metric formulations | **Completed**  |
| **02** | **Data Ingestion & Understanding**     | FRED API extraction, Yahoo Finance blue-chips, macro EDA   | ⏳ _Next Step_ |
| **03** | **Mathematical Data Preparation**      | Fractional differentiation ($d^*$), ADF tests, lag shifts  |  ⏳ _Pending_  |
| **04** | **Modeling & Purged Cross-Validation** | Purged K-Fold CV, XGBoost/LightGBM, SHAP attribution       |  ⏳ _Pending_  |
| **05** | **Executive Delivery & Export**        | Star-schema dimensional tables, Power BI macro cockpit     |  ⏳ _Pending_  |
