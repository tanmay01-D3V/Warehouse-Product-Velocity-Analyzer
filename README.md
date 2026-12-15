# Warehouse Product Velocity Groups for Stock Planning

## Case Study 159

### Project Introduction

This project implements an unsupervised machine learning solution for warehouse product segmentation using KMeans clustering. The goal is to group products by their velocity (how fast they move through the warehouse) to inform stock planning decisions such as product placement near dispatch areas and discontinuation reviews.

**Case Study Number:** 159  
**Project Title:** Warehouse Product Velocity Groups for Stock Planning  
**Subject:** Machine Learning Fundamentals  
**Module:** VII – Unsupervised Learning  
**Course Outcome:** CO4

### Problem Statement

A distribution warehouse wants to group products by how fast they move so that fast movers stay near the dispatch area and slow movers are reviewed for discontinuation. The system must cluster products using:
- Monthly sales frequency
- Average unit value
- Supplier lead time (days)
- Shelf life (days)

### Problem Objectives

1. Cluster products into three velocity groups: Fast Movers, Moderate Movers, and Slow Movers
2. Provide stock-holding suggestions for each velocity group
3. Deploy a Streamlit application for interactive predictions
4. Ensure reproducibility through fixed random seeds and saved model artifacts

### Technology Stack

- **Python**: Core programming language
- **Pandas**: Data manipulation and aggregation from stock ledger
- **NumPy**: Numerical computations
- **Matplotlib**: Static visualizations
- **Seaborn**: Statistical data visualizations
- **Scikit-Learn**: KMeans clustering, StandardScaler, silhouette score
- **Streamlit**: Interactive web application for predictions
- **Joblib**: Model persistence and loading

### Machine Learning Methodology

**Algorithm**: KMeans (3 clusters, random_state=42, n_init=10)

The KMeans algorithm partitions products into 3 clusters by minimizing the within-cluster sum of squares (inertia). Since this is unsupervised learning, there are no labeled training data— the model discovers natural groupings based on product characteristics.

**Feature Scaling**: StandardScaler is applied because KMeans uses Euclidean distance, and features with larger numeric ranges would dominate the distance calculation. All features are scaled to mean=0 and std=1.

**Cluster Label Assignment**: Clusters are labeled based on actual profile analysis (highest monthly sales frequency = Fast Movers, intermediate = Moderate Movers, lowest = Slow Movers), not assumed cluster IDs.

### Dataset

The project uses a synthetic stock ledger containing 600 unique warehouse products with 3,000 transaction records.

**File**: `data/warehouse_products.csv`
- **product_id**: Product identifier (PROD_0001 through PROD_00600)
- **monthly_sales_frequency**: Average units sold per month
- **avg_unit_value**: Average unit price in USD
- **supplier_lead_time_days**: Average supplier delivery time in days
- **shelf_life_days**: Product shelf life in days

**File**: `data/stock_ledger.csv`
- Transaction-level records with product_id, transaction_date, quantity_sold, unit_value, supplier_lead_time_days, shelf_life_days

### Feature Engineering

Monthly sales frequency is calculated as total quantity sold divided by the observation window in months (computed from the date range of actual transactions per product). Average unit value, supplier lead time, and shelf life are calculated as means per product across all their transactions.

### KMeans Clustering

Three clusters are used because the business problem naturally divides products into:
- **Fast Movers**: High monthly sales frequency, positioned near dispatch
- **Moderate Movers**: Intermediate sales frequency, balanced inventory
- **Slow Movers**: Low monthly sales frequency, reviewed for discontinuation

The cluster-to-label mapping is derived from the actual data profiles, ensuring cluster ID 0 does not automatically mean "Fast Movers."

### Model Artifacts

- `models/scaler.pkl`: Fitted StandardScaler for feature normalization
- `models/kmeans_model.pkl`: Trained KMeans clustering model
- `models/cluster_labels.json`: Mapping from cluster IDs to business labels

### Streamlit Application

The application (`app.py`) provides an interactive interface for predicting a product's velocity group:

**URL**: `streamlit run app.py`

**Input Panel**:
- Monthly sales frequency (units per month)
- Average unit value (USD)
- Supplier lead time (days)
- Shelf life (days)

**Prediction**: When the "Predict Velocity Group" button is clicked, the app:
1. Constructs a Pandas DataFrame from the four inputs
2. Loads the fitted scaler and transforms the input
3. Passes the scaled input to the saved KMeans model
4. Converts the predicted cluster ID to its business label
5. Displays the velocity group and stock-holding suggestion

**Output**:
- `st.success()` for Fast Movers with near-dispatch stock recommendations
- `st.info()` for Moderate Movers with balanced inventory suggestions
- `st.warning()` for Slow Movers with ageing inventory review suggestions

### Seasonal Product Review

**Important Limitation**: The four-feature model does not include an explicit seasonality feature. Products may appear slow-moving during off-season periods even with high seasonal demand. The system communicates that:

1. Seasonal products should be reviewed separately from regular velocity clustering
2. Historical demand from comparable seasonal periods should be considered
3. A single month's sales frequency may be misleading for off-season products
4. Discontinuation decisions should not be made solely from off-season cluster assignments

The Streamlit application includes a seasonal product caution warning in the sidebar.

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd warehouse-product-velocity

# Install dependencies
pip install -r requirements.txt

# Launch the Streamlit application
streamlit run app.py
```

### Notebook Execution

```bash
jupyter notebook
# Open and run: notebooks/warehouse_clustering.ipynb
```

This will execute the complete ML workflow from synthetic data generation through model training, evaluation, and visualization.

### Requirements

```
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.3.0
streamlit>=1.25.0
joblib>=1.3.0
jupyter>=1.0.0
ipykernel>=6.25.0
pytest>=7.4.0
```

### Output Artifacts

- **data/stock_ledger.csv**: Transaction-level ledger with 3,000 records for 600 products
- **data/warehouse_products.csv**: Product-level dataset with 600 rows and 5 features
- **models/scaler.pkl**: Fitted StandardScaler
- **models/kmeans_model.pkl**: Trained KMeans model (3 clusters)
- **models/cluster_labels.json**: Cluster ID to label mapping
- **notebooks/warehouse_clustering.ipynb**: Complete Jupyter notebook with 13 sections
- **app.py**: Streamlit application for velocity group prediction

### Cluster Interpretation

| Cluster ID | Business Label | Mean Monthly Sales Frequency | Typical Characteristics |
|------------|---------------|------------------------------|------------------------|
| (derived) | Fast Movers | Highest | High velocity, near-dispatch placement |
| (derived) | Moderate Movers | Intermediate | Balanced inventory, periodic review |
| (derived) | Slow Movers | Lowest | Ageing stock, discontinuation review |

The mapping is determined by sorting clusters by mean monthly sales frequency and assigning labels accordingly.

### Seasonal Product Caveat

> **⚠️ Important**: Products with low monthly sales frequency during off-season periods may experience high demand during specific seasons. Historical seasonal demand should be considered separately. Discontinuation decisions must not be based solely on off-season cluster assignments. The model does not automatically detect seasonality.

### License

This project is for academic purposes, Case Study 159, Machine Learning Fundamentals.