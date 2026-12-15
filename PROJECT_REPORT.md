# Warehouse Product Velocity Groups for Stock Planning
## Machine Learning Project Report

### Student Details

| Particular | Details |
|---|---|
| Student Name | **[Enter your full name]** |
| Roll / Registration Number | **[Enter your roll or registration number]** |
| Program / Department | **[Enter your program and department]** |
| College / University | **[Enter your college or university]** |
| Course | Machine Learning Fundamentals |
| Module | VII — Unsupervised Learning |
| Case Study | 159 |
| Course Outcome | CO4 |
| Submitted To | **[Enter professor's name]** |
| Academic Year / Semester | **[Enter academic year and semester]** |
| Submission Date | **[Enter submission date]** |

> Replace the bracketed fields with your own academic details before submitting.

---

## Abstract

Warehouses handle products with different sales patterns, values, supplier lead times, and shelf-life constraints. This project demonstrates an unsupervised machine-learning workflow for grouping products into three stock-planning categories: **Fast Movers**, **Moderate Movers**, and **Slow Movers**.

A synthetic stock ledger containing 3,000 transaction records for 600 products was generated for this academic project. Transaction data was aggregated into four product-level features: monthly sales frequency, average unit value, supplier lead time, and shelf life. The features were standardized with `StandardScaler`, then grouped with a three-cluster KMeans model. Since KMeans cluster numbers have no inherent business meaning, clusters were mapped to velocity labels by ordering their mean monthly sales frequency.

The trained scaler, KMeans model, and cluster-label mapping are saved as model artifacts. A Streamlit application loads these artifacts and accepts four product attributes to display a predicted group and a stock-planning suggestion. On the current generated dataset, the silhouette score is approximately **0.404**. However, the average monthly sales frequencies of the clusters are very close, so the velocity labels should be treated as a preliminary interpretation rather than proof of clearly separated demand rates. The dataset is synthetic, and the model does not explicitly account for seasonality; therefore, its output is a demonstration and decision-support aid, not validated operational advice.

**Keywords:** Unsupervised learning, KMeans, warehouse inventory, product segmentation, feature scaling, Streamlit.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Problem Statement](#2-problem-statement)
3. [Aim, Objectives, and Scope](#3-aim-objectives-and-scope)
4. [Proposed Solution](#4-proposed-solution)
5. [Tools and Technologies](#5-tools-and-technologies)
6. [Dataset Description](#6-dataset-description)
7. [Data Preparation and Feature Engineering](#7-data-preparation-and-feature-engineering)
8. [Exploratory Data Analysis](#8-exploratory-data-analysis)
9. [Machine-Learning Methodology](#9-machine-learning-methodology)
10. [Application and Model Artifacts](#10-application-and-model-artifacts)
11. [Results](#11-results)
12. [Testing and Reproducibility](#12-testing-and-reproducibility)
13. [Limitations and Responsible Use](#13-limitations-and-responsible-use)
14. [Future Enhancements](#14-future-enhancements)
15. [Conclusion](#15-conclusion)
16. [Project Structure](#16-project-structure)
17. [How to Run the Project](#17-how-to-run-the-project)
18. [References](#18-references)

---

## 1. Introduction

Inventory management requires understanding how products move through a warehouse. A product sold frequently may need to be readily accessible and replenished regularly. A product with slower movement may require periodic ageing-stock review. Products also differ in unit value, supplier lead time, and shelf life, all of which may affect planning decisions.

This project applies KMeans clustering to product-level data and presents the resulting grouping through a small interactive Streamlit application. It is an academic demonstration of an end-to-end unsupervised-learning workflow: generating data, creating features, scaling, clustering, interpreting clusters, saving artifacts, and making an interactive prediction.

The work is associated with **Case Study 159** for **Machine Learning Fundamentals**, **Module VII — Unsupervised Learning**, and **Course Outcome CO4**.

## 2. Problem Statement

A distribution warehouse wants to group products according to their movement and related stock characteristics. The groups should help staff consider product placement, replenishment, and ageing-stock review.

The project uses these product attributes:

- Monthly sales frequency
- Average unit value
- Supplier lead time in days
- Shelf life in days

The desired business interpretation consists of Fast Movers, Moderate Movers, and Slow Movers.

## 3. Aim, Objectives, and Scope

### 3.1 Aim

To develop a reproducible unsupervised-learning demonstration that groups warehouse products and exposes the resulting model through an interactive local application.

### 3.2 Objectives

1. Generate a synthetic transaction ledger for product-level analysis.
2. Aggregate transaction records into meaningful product features.
3. Standardize the features before applying a distance-based clustering algorithm.
4. Train a KMeans model with three clusters.
5. interpret cluster profiles and map internal cluster IDs to business labels.
6. Save the trained model artifacts so the application can load them without retraining.
7. Build a Streamlit interface that accepts product attributes and presents a predicted group and corresponding suggestion.
8. Communicate the limitations of synthetic data and missing seasonality information.

### 3.3 Scope

The project covers a local prototype for product grouping and prediction. It does not connect to a live warehouse, supplier system, point-of-sale platform, or inventory database. The stock suggestions are general business rules associated with each group; they are not optimized reorder quantities or a full inventory policy.

## 4. Proposed Solution

The solution is divided into two main parts:

1. **Notebook workflow:** generates and explores data, engineers product-level features, trains and evaluates KMeans, interprets clusters, and saves the fitted artifacts.
2. **Streamlit application:** loads the fitted artifacts, accepts four input values, assigns an input to a cluster, maps the cluster to a business label, and displays a suggestion.

The general workflow is:

```text
Synthetic stock ledger
        ↓
Product-level feature engineering
        ↓
Feature standardization
        ↓
KMeans clustering (3 clusters)
        ↓
Cluster profiling and business-label mapping
        ↓
Saved scaler, model, and label map
        ↓
Streamlit prediction interface
```

## 5. Tools and Technologies

| Tool / Library | Use in the project |
|---|---|
| Python | Main programming language |
| Pandas | Reading, cleaning, aggregating, and summarizing tabular data |
| NumPy | Numeric operations and reproducible synthetic-data generation |
| Scikit-learn | Standardization, KMeans clustering, PCA, and evaluation metrics |
| Matplotlib and Seaborn | Exploratory plots and cluster visualization |
| Joblib | Saving and loading fitted model objects |
| JSON | Persisting the cluster-ID-to-label mapping |
| Streamlit | Interactive local web application |
| Jupyter | Notebook-based workflow and presentation of analysis |

Dependency versions and compatibility constraints are listed in `requirements.txt`.

## 6. Dataset Description

### 6.1 Data source

No real warehouse ledger was supplied for this project. The notebook generates a **synthetic** dataset for educational demonstration. It creates a set of 600 product IDs and 3,000 transaction records, with transaction dates sampled across 2024. Each product is assigned a synthetic category; values, lead times, shelf lives, quantities, and dates are generated using the notebook's defined distributions.

The results should therefore not be interpreted as findings about a real warehouse.

### 6.2 Files

#### `data/stock_ledger.csv`

Transaction-level data with the following fields:

| Field | Description |
|---|---|
| `product_id` | Product identifier |
| `transaction_date` | Date of the transaction |
| `quantity_sold` | Quantity recorded as sold |
| `unit_value` | Unit value recorded for the transaction |
| `supplier_lead_time_days` | Supplier lead time recorded in days |
| `shelf_life_days` | Shelf life recorded in days |

#### `data/warehouse_products.csv`

Product-level table containing one row per product, the `product_id`, and the four model features. The KMeans model is trained on the four numeric features, not on the product identifier.

### 6.3 Dataset size

The current generated files contain:

- **3,000** transaction records
- **600** unique products
- **600** product-level rows
- **4** numeric input features for clustering

## 7. Data Preparation and Feature Engineering

The transaction ledger is grouped by `product_id`. For each product, the workflow calculates:

### 7.1 Monthly sales frequency

The total quantity sold is divided by the product's observation period in months:

```text
observation_days = last_transaction_date - first_transaction_date
observation_months = max(1, ceil(observation_days / 30))
monthly_sales_frequency = total_quantity_sold / observation_months
```

The minimum of one month avoids division by zero and avoids treating a product observed over a short span as having a zero-length observation period. This is a simplified estimate based on available transaction dates, rather than a full calendar-month or time-series demand calculation.

### 7.2 Other product features

- **Average unit value:** arithmetic mean of transaction unit values for that product.
- **Supplier lead time:** arithmetic mean of recorded lead-time values for that product.
- **Shelf life:** arithmetic mean of recorded shelf-life values for that product.

The aggregated result is written to `data/warehouse_products.csv` for model training and application display.

## 8. Exploratory Data Analysis

The notebook checks the transaction data's shape, sample rows, missing-value counts, duplicate-row count, and descriptive statistics. It also plots the distribution of monthly sales frequency.

These checks help identify obvious data-quality problems and understand feature ranges before clustering. Because the data is synthetic and generated by code, these checks do not replace validation against real operational records.

The product-level dataset is also summarized numerically. Its current feature averages are approximately:

| Feature | Dataset mean |
|---|---:|
| Monthly sales frequency | 3.357 units per month |
| Average unit value | 65.34 |
| Supplier lead time | 12.58 days |
| Shelf life | 329.41 days |

The unit value is generated in the dataset's chosen currency units; the project does not define a separate currency-conversion process.

## 9. Machine-Learning Methodology

### 9.1 Why unsupervised learning?

The dataset does not contain trusted ground-truth labels such as “Fast,” “Moderate,” or “Slow.” Therefore, the task is treated as unsupervised learning: the algorithm groups observations based on the similarity of their features, rather than learning to predict known target labels.

### 9.2 Feature scaling

KMeans uses distances between observations. The input features have different units and ranges: for example, unit values and shelf life can have much larger numeric values than monthly sales frequency. Without scaling, features with larger magnitudes could dominate the distance calculation.

The project fits a `StandardScaler` to the four feature columns. For a feature value \(x\), standardization is:

```text
z = (x - mean of feature) / standard deviation of feature
```

The fitted scaler is saved and reused by the application, ensuring that new inputs are transformed using the same training statistics.

### 9.3 KMeans clustering

The project uses:

- Number of clusters (`n_clusters`): **3**
- Random state: **42**
- Initializations (`n_init`): **10**

KMeans assigns observations to cluster centers and iteratively updates those centers to reduce the within-cluster sum of squares, also called inertia. The random state and initialization settings support reproducibility.

Three clusters were selected to align with the business requirement for three groups. This choice is a project requirement and should not be confused with proof that three is statistically optimal for all warehouse data.

### 9.4 Cluster interpretation

The numeric IDs created by KMeans are arbitrary internal identifiers. To interpret them:

1. The notebook calculates the mean monthly sales frequency for each cluster.
2. It sorts clusters from highest to lowest mean frequency.
3. It labels the highest as Fast Movers, the middle as Moderate Movers, and the lowest as Slow Movers.
4. The resulting mapping is saved in `models/cluster_labels.json`.

The grouping itself uses all four standardized features, while this business-label mapping uses the clusters' monthly-sales averages. As the results show, cluster IDs are not fixed business categories and can change when the model or data changes.

### 9.5 Evaluation

The notebook reports:

- **Inertia:** within-cluster sum of squares for the fitted KMeans model. It is useful for comparisons under consistent data and scaling, but its absolute value is not a standalone quality score.
- **Silhouette score:** compares within-cluster cohesion to separation from other clusters. Values closer to 1 generally indicate better separation, values near 0 indicate overlapping groups, and negative values can indicate poorly assigned observations.

Because there are no ground-truth labels, classification accuracy, precision, recall, and a confusion matrix are not applicable to this clustering workflow.

## 10. Application and Model Artifacts

### 10.1 Streamlit application

The application is implemented in `app.py`. It accepts:

1. Monthly sales frequency
2. Average unit value
3. Supplier lead time in days
4. Shelf life in days

When the user selects **Predict Velocity Group**, the application creates a one-row input table in the model's expected feature order, transforms it with the saved scaler, obtains a cluster prediction from KMeans, and looks up its business label. It then displays a stock-holding suggestion.

The current general suggestions are:

| Group | Example planning suggestion |
|---|---|
| Fast Movers | Keep near dispatch and monitor replenishment regularly. |
| Moderate Movers | Maintain balanced inventory and review periodically. |
| Slow Movers | Review ageing stock and consider appropriate follow-up, such as transfer or markdown. |

These suggestions are explanatory business rules, not quantities calculated by the model.

### 10.2 Saved artifacts

| Artifact | Purpose |
|---|---|
| `models/scaler.pkl` | Fitted feature scaler |
| `models/kmeans_model.pkl` | Fitted three-cluster KMeans model |
| `models/cluster_labels.json` | Mapping from KMeans cluster IDs to business labels |

Saving the artifacts allows the app to make predictions without refitting the model on every run.

## 11. Results

The following values were measured from the current product-level CSV and saved model artifacts:

### 11.1 Overall model results

| Measure | Current result |
|---|---:|
| Product records used | 600 |
| Model features | 4 |
| Number of clusters | 3 |
| KMeans inertia | 1,152.75 |
| Mean silhouette score | 0.4042 |

The silhouette score indicates some cluster structure, but it does not by itself establish that the categories are operationally meaningful. This is particularly important because the generated data does not encode distinct demand-velocity groups by design.

### 11.2 Cluster profiles

| Cluster ID | Business label | Product count | Mean monthly sales frequency | Mean unit value | Mean lead time (days) | Mean shelf life (days) |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Fast Movers | 444 | 3.3690 | 52.57 | 13.54 | 357.79 |
| 2 | Moderate Movers | 101 | 3.3685 | 148.86 | 13.75 | 368.22 |
| 1 | Slow Movers | 55 | 3.2376 | 15.01 | 2.67 | 29.06 |

The “Fast” and “Moderate” cluster means differ by only about **0.0005 units per month** in this run. Therefore, the labels should be described as a mapping based on the relative cluster means, not as evidence of a practically meaningful difference in sales velocity. The model's clusters also reflect differences in other features, notably unit value, lead time, and shelf life.

The distribution is imbalanced: the largest cluster contains 444 of the 600 products. In a real deployment, the cluster sizes and feature profiles should be discussed with warehouse staff and validated against actual demand history before using these labels for decisions.

### 11.3 Example application input

An illustrative input is:

| Input | Example |
|---|---:|
| Monthly sales frequency | 3.5 |
| Average unit value | 65 |
| Supplier lead time | 13 days |
| Shelf life | 335 days |

With the current saved model, this input is assigned to **Cluster ID 0**, mapped to **Fast Movers**. This output is specific to the current fitted artifacts. A cluster ID is an internal model label, not a universal definition of “fast.”

## 12. Testing and Reproducibility

The project was checked by:

- Executing the notebook from start to finish.
- Compiling `app.py` to check Python syntax.
- Loading the saved scaler, KMeans model, and label mapping.
- Checking that the scaler expects the same four input features as the application.
- Verifying that the saved KMeans model contains three clusters.
- Running the Streamlit app script and confirming that its prediction flow completes without an application exception.
- Confirming compatible dependency installation for the project environment.

The notebook fixes the random seed at 42 for repeatable synthetic-data generation and model initialization. Reproducibility also depends on using compatible package versions and running the notebook in order.

## 13. Limitations and Responsible Use

1. **Synthetic data:** The current results are generated for coursework and may not represent a real warehouse's demand patterns.
2. **Weak velocity separation:** The mean monthly sales frequencies are very close across clusters, especially for the Fast and Moderate groups. The business names may overstate how distinct those groups are.
3. **No ground-truth validation:** There are no expert-assigned labels against which to measure classification-style accuracy.
4. **No explicit seasonality:** The four features do not represent seasonal patterns, promotional spikes, or year-over-year demand.
5. **Simplified frequency calculation:** The observation period is based on the dates found for each product and a 30-day month approximation. Products with sparse records may have an unstable estimate.
6. **KMeans assumptions:** KMeans uses distance to cluster centers and may not represent every shape or structure found in real data.
7. **Fixed number of clusters:** Three clusters were chosen to match the assignment's requested business groups, rather than being presented as universally optimal.
8. **No inventory optimization:** The app does not calculate safety stock, reorder points, order quantities, storage cost, or service levels.
9. **Human review is necessary:** Seasonal products and products near cluster boundaries should be reviewed with historical demand and operational context before stock decisions are made.

Accordingly, the application should be used as an educational prototype and a decision-support demonstration, not as an autonomous inventory-management system.

## 14. Future Enhancements

Possible future work includes:

1. Replace synthetic transactions with anonymized, validated warehouse records.
2. Calculate demand using consistent calendar periods and a longer transaction history.
3. Add time-series features such as month-of-year demand, trend, variability, and promotional indicators.
4. Compare clustering choices and numbers of clusters using suitable metrics and domain review.
5. Validate cluster profiles with warehouse staff and historical business outcomes.
6. Report uncertainty or flag products near cluster boundaries for manual review.
7. Add inventory measures such as stock on hand, stock-outs, reorder points, and service levels.
8. Add automated tests for feature order, artifact loading, prediction mapping, and missing-data behavior.
9. Improve the application with batch upload and downloadable product-level results.

## 15. Conclusion

This project demonstrates an end-to-end workflow for warehouse product segmentation using Python, Pandas, Scikit-learn, and Streamlit. It generates a synthetic transaction ledger, aggregates it into four product features, standardizes the features, fits a three-cluster KMeans model, profiles the resulting groups, and saves the artifacts for use in an interactive app.

The current saved model produces a silhouette score of approximately 0.4042, but the measured cluster profiles show that monthly sales frequencies are very close—particularly for the Fast and Moderate labels. This highlights an important conclusion: clustering output must be interpreted critically, and model-generated categories are not automatically meaningful business insights. Real operational use would require real data, domain validation, stronger demand features, and explicit seasonal analysis.

## 16. Project Structure

```text
Machine_Learning_Final_Project/
├── app.py
├── requirements.txt
├── data/
│   ├── stock_ledger.csv
│   └── warehouse_products.csv
├── models/
│   ├── cluster_labels.json
│   ├── kmeans_model.pkl
│   └── scaler.pkl
├── notebooks/
│   └── warehouse_clustering.ipynb
├── README.md
├── PROJECT_REPORT.md
└── VIVA_SCRIPT.md
```

## 17. How to Run the Project

### 17.1 Install dependencies

From the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 17.2 Start the Streamlit app

With the virtual environment active:

```bash
streamlit run app.py
```

Alternatively, on macOS or Linux, run it directly using the project environment:

```bash
./.venv/bin/streamlit run app.py
```

Streamlit prints a local URL, commonly `http://localhost:8501`, which can be opened in a browser.

### 17.3 Run the notebook

Start Jupyter from the project directory:

```bash
./.venv/bin/jupyter notebook
```

Open `notebooks/warehouse_clustering.ipynb` and execute its cells in order. Running the notebook regenerates the data and model artifacts.

## 18. References

1. Scikit-learn documentation, **KMeans**: <https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html>
2. Scikit-learn documentation, **StandardScaler**: <https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html>
3. Scikit-learn documentation, **Silhouette Coefficient**: <https://scikit-learn.org/stable/modules/clustering.html#silhouette-coefficient>
4. Streamlit documentation: <https://docs.streamlit.io/>
5. Pandas documentation: <https://pandas.pydata.org/docs/>

---

**Academic note:** This report describes the current project implementation and current saved artifacts. If the notebook is rerun with changed code, dependencies, or generated data, recheck the result tables and example prediction before submitting the report.
