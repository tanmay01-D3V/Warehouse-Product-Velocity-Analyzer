# Warehouse Product Velocity Groups for Stock Planning

Case Study 159 | Machine Learning Fundamentals | Module VII | CO4

## Overview

This project segments 600 synthetic warehouse products into exactly three groups using four features: monthly sales transaction frequency, average unit value, supplier lead time, and shelf life. The final application uses a fitted preprocessing pipeline and fitted K-Means model to predict a relative velocity group and provide a rule-based stock-holding suggestion.

The data is synthetic and illustrative, not real warehouse evidence.

## Dataset

- 600 unique products in `data/product_catalog.csv`
- 12-month transaction ledger in `data/stock_ledger.csv`
- Observation window: 2024-01-01 to 2024-12-31
- Product feature table: `data/warehouse_products.csv`

Monthly sales frequency is calculated as:

`monthly_sales_frequency = valid sales transaction count / 12`

The catalog is the base table, so products with no transactions remain in the feature table. Their unit value falls back to the catalog reference unit value.

## Features

1. `monthly_sales_frequency` — valid sales transactions per month
2. `avg_unit_value` — mean valid transaction unit value
3. `supplier_lead_time_days` — product supplier lead time
4. `shelf_life_days` — product shelf life

## ML workflow

The notebook compares StandardScaler, RobustScaler, log1p-frequency plus StandardScaler, log1p-frequency plus RobustScaler, and Yeo-Johnson PowerTransformer. K-Means is evaluated with exactly three clusters and multiple seeds. Metrics include inertia, silhouette, Davies-Bouldin, Calinski-Harabasz, cluster sizes, and Adjusted Rand Index stability.

The selected configuration is exported in `reports/model_comparison.csv`. Actual profiles and labels are exported in `reports/cluster_profiles.csv`.

## Streamlit app

```bash
# macOS/Linux
python -m streamlit run app.py

# Windows
py -m streamlit run app.py
```

The app validates all four inputs, applies the saved preprocessing pipeline, predicts cluster membership, displays centroid distances and the relevant profile, and provides a stock-holding suggestion. Boundary distances are heuristic, not calibrated probabilities.

## Installation

```bash
# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Windows
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Generate the datasets and train/save the project by running the notebook cells from top to bottom:

```bash
jupyter notebook notebooks/warehouse_clustering.ipynb
```

Alternatively, open `notebooks/warehouse_clustering.ipynb` in JupyterLab and choose **Run All Cells**.

## Tests

```bash
# macOS/Linux
.venv/bin/pytest -q

# Windows
py -m pytest -q
```

## Project structure

- `notebooks/warehouse_clustering.ipynb` — source of truth for data generation, feature engineering, model experiments, and artifact persistence
- `app.py` — Streamlit inference application
- `data/` — catalog, ledger, and product feature CSVs
- `models/` — pipeline, K-Means model, labels, and metadata
- `reports/` — data quality, model comparison, and cluster profiles
- `tests/` — automated pytest suite
- `Warehouse_Product_Velocity_Groups_Case_Study_159_Advanced_Final.docx` — academic report
- `VIVA_PREPARATION.md` — viva preparation
- `reports/STOCK_ACTION_REPORT.md` — half-page stock-action report

## Business labels

- Fast Movers: highest actual mean monthly sales frequency
- Moderate Movers: middle actual mean monthly sales frequency
- Slow Movers: lowest actual mean monthly sales frequency

These names rank groups in the fitted dataset; they are not supervised ground-truth categories.

## Limitations

Seasonal products should be reviewed using comparable historical seasonal periods. The model does not detect seasonality or forecast future demand. It does not calculate reorder quantities, safety stock, purchasing quantities, or discontinuation decisions.
