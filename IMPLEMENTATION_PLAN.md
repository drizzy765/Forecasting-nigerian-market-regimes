# 📋 Implementation Plan: Macro-Economic Regime Classification & Factor Forecasting

## 📌 Executive Summary
* **Objective:** Predict macro-economic and equity market regimes in Nigeria using machine learning.
* **Core Techniques:** Fractional Differentiation, Purged K-Fold Cross-Validation, XGBoost / Random Forest, and MLflow experiment tracking.
* **Final Deliverable:** Python modular research pipeline + Power BI Interactive Macroeconomic Risk Cockpit.

---

## 🏗️ Architecture & Pipeline Phases

### Phase 1: Business & Domain Understanding (`01-business-understanding.ipynb`)
- Formulate regime definitions:
  - **Regime 0 (Expansion / Bull):** Positive index return, low/moderate volatility, stable/decreasing yield spread.
  - **Regime 1 (Stagflation / Bear):** Negative index return, high domestic inflation, tightening monetary policy.
  - **Regime 2 (High-Volatility / Liquidity Shock):** Extreme currency volatility, Brent crude plunge, rapid FX parallel spread blowout.
- Establish success metrics: Macro F1-Score, Area Under Precision-Recall Curve (PR-AUC), and Brier Score for probability calibration.

---

### Phase 2: Data Acquisition & Understanding (`02-data-understanding.ipynb` & `src/data_ingestion.py`)
- **Macro Features (FRED API & Local Drops):**
  - Brent Crude Oil Prices (`DCOILBRENTEU`)
  - US 10-Year Treasury Yield (`DGS10`)
  - US-Nigeria Inflation Differential / Headline CPI
  - CBN Monetary Policy Rate (MPR) & M2 Liquidity
  - NGN/USD Official vs. Parallel Market Spread
- **Market Features (Yahoo Finance & Local Equities):**
  - Benchmark Index proxy (NGXASI / Top Blue-Chips: MTNN, DANGCEM, GTCO)
  - Rolling Realized Volatility ($\sigma_t$)
  - Moving Average Distance ($\text{Price} / \text{SMA}_{200} - 1$)
- **Data Hygiene:** Correct for reporting publication lags (avoid look-ahead bias by shifting macro indicators by 1–2 months).

---

### Phase 3: Mathematical Feature Engineering (`03-data-preparation.ipynb` & `src/data_preparation.py`)
- **Stationarity vs. Memory Optimization (Fractional Differencing):**
  $$\Delta^d X_t = \sum_{k=0}^{\infty} (-1)^k \binom{d}{k} X_{t-k} = X_t - dX_{t-1} + \frac{d(d-1)}{2!}X_{t-2} - \dots$$
  - Implement fixed-width window fractional differentiation.
  - Compute minimum $d \in [0, 1]$ satisfying the Augmented Dickey-Fuller (ADF) test ($p < 0.05$) while maximizing Pearson correlation with the raw series.
- **Regime Labeling via $\ell_1$-Trend Filtering / Thresholding:**
  - Construct discrete ground-truth labels based on filtered returns and realized volatility states.
- **Export:** Save cleaned and synchronized dataset to `data/processed/master_regime_dataset.csv`.

---

### Phase 4: Modeling & Validation (`04-modeling-evaluation-econ.ipynb` & `src/model_evaluation.py`)
- **Validation Engine (Purged & Embargoed K-Fold CV):**
  - Purge training observations whose labels overlap with the test fold evaluation period.
  - Apply an embargo period directly after each test fold to account for serial auto-correlation in economic data.
- **Model Training & Comparison:**
  - Baseline: Multinomial Logistic Regression / ElasticNet
  - Non-linear Champions: XGBoost Classifier, LightGBM, and Random Forest Classifier
  - Metric Tracking: Log-Loss, Balanced Accuracy, Precision, Recall, and Confusion Matrix.
- **Model Explainability:**
  - Global and Local SHAP (SHapley Additive exPlanations) values to extract factor importances (e.g., Oil shock vs. FX devaluation).

---

### Phase 5: Power BI Data Preparation & Analytics (`05-powerbi-data-export.ipynb`)
- Consolidate model outputs into relational tables:
  1. `fact_regime_predictions.csv`: Date, Actual Regime, Predicted Regime, Class Probabilities ($P_0, P_1, P_2$).
  2. `fact_feature_importance.csv`: Feature Name, SHAP Importance Value, Macro Category.
  3. `dim_macro_indicators.csv`: Date, Oil Price, Inflation, MPR, FX Spread, Stationarized Series.
- Design Power BI schema with interactive timeline slicing, regime probability distribution curves, and macroeconomic scenario stress testing.
