# Forecasting Nigerian Market Regimes

A machine learning and financial econometrics project designed to classify and forecast market regimes across Nigerian macroeconomic and equities indicators (NGX, FRED macro indicators) using advanced techniques including Fractional Differentiation, Purged K-Fold Cross Validation, and XGBoost.

## Project Structure

```
forecasting-nigerian-market-regimes
┣ 📂 data
┃ ┣ 📂 raw                  # Unprocessed FRED and NGX data
┃ ┗ 📂 processed            # Fractionally differentiated & stationary data
┣ 📂 images                 # PowerBI dashboard screenshots and model plots
┣ 📂 notebooks
┃ ┣ 📜 01-business-understanding.ipynb      # Project goals and CRISP-DM setup
┃ ┣ 📜 02-data-understanding.ipynb          # EDA of Nigerian macro & market data
┃ ┣ 📜 03-data-preparation.ipynb            # Fractional differentiation & feature engineering
┃ ┣ 📜 04-modeling-evaluation-econ.ipynb    # XGBoost training & Purged K-Fold CV
┃ ┗ 📜 05-powerbi-data-export.ipynb         # Preparing final outputs for PowerBI consumption
┣ 📂 src
┃ ┣ 📜 data_ingestion.py                    # FRED API & yfinance extraction scripts
┃ ┣ 📜 data_preparation.py                  # Stationarity tests (ADF) & math transformations
┃ ┗ 📜 model_evaluation.py                  # Custom Purged CV and metric calculations
┣ 📜 .gitignore
┣ 📜 requirements.txt
┗ 📜 README.md                              # Public-facing methodology overview
```

## Methodology & Workflow

1. **Business Understanding**: Define regime classification objectives, target financial indicators, and CRISP-DM pipeline.
2. **Data Understanding**: Ingest and explore Nigerian market data (NGX), exchange rates, inflation, and global commodities from FRED and Yahoo Finance.
3. **Data Preparation**: Address non-stationarity via fractional differentiation ($d$) preserving memory, apply feature scaling and lag engineering.
4. **Modeling & Evaluation**: Train XGBoost regime classifiers evaluated using Purged K-Fold Cross Validation with embargoing to prevent leakage.
5. **Dashboard & Reporting**: Export processed features and regime predictions for interactive reporting in PowerBI.
