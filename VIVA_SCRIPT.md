# Warehouse Product Velocity Groups — Viva Script

## Opening

Good morning. My project is **Warehouse Product Velocity Groups for Stock Planning**. It uses unsupervised machine learning to group warehouse products by their sales velocity and other product characteristics. The goal is to help warehouse staff think about product placement, inventory reviews, and replenishment.

## Problem and Objective

A warehouse may handle many products, but they do not all move at the same rate. Fast-moving products may need to be kept near dispatch, while slow-moving products may need an ageing-stock review. My objective was to group products into three categories:

- **Fast Movers**
- **Moderate Movers**
- **Slow Movers**

The model uses monthly sales frequency, average unit value, supplier lead time, and shelf life.

## Data and Feature Engineering

For this project, I used a **synthetic stock ledger** with 3,000 transaction records covering 600 products. I generated the data because a real warehouse ledger was not provided.

The transaction-level data is in `data/stock_ledger.csv`. I aggregated it by product to create `data/warehouse_products.csv`.

The product-level features are:

1. **Monthly sales frequency** — total quantity sold divided by the product's observation period in months. The period is based on the dates recorded for that product, with a minimum of one month.
2. **Average unit value** — the mean transaction unit value for the product.
3. **Supplier lead time** — the mean recorded supplier delivery time in days.
4. **Shelf life** — the mean recorded shelf life in days.

`product_id` identifies each product; it is not used as a model feature.

## Why KMeans and Scaling?

I used **KMeans with three clusters** because the project asks for three product groups and KMeans groups observations by their distance in feature space. It is an unsupervised method, so I did not provide pre-existing Fast, Moderate, or Slow labels as training targets.

I applied `StandardScaler` before clustering. The features have different units and ranges—for example, unit value is in dollars while shelf life is in days. Scaling prevents a feature with larger numeric values from dominating distance calculations.

## How I Interpreted the Clusters

KMeans assigns internal cluster IDs, but those IDs do not have a business meaning or guaranteed order. After training, I compared the clusters' mean monthly sales frequencies:

- The cluster with the highest mean frequency is labeled **Fast Movers**.
- The middle cluster is labeled **Moderate Movers**.
- The cluster with the lowest mean frequency is labeled **Slow Movers**.

So, if the application shows **Fast Movers, Cluster ID 0**, that means cluster 0 was mapped to Fast Movers for this particular trained model. The number 0 itself does not mean “fast,” and cluster IDs can change if the model is retrained.

I also calculate the silhouette score as one diagnostic of how separated the clusters are. It is a useful summary, but it does not prove that the groups are perfect or that every product is an obvious fit.

## Application Demonstration

The Streamlit app is in `app.py`. It loads the saved scaler, KMeans model, and cluster-label mapping from the `models/` folder.

For a prediction, the app:

1. Takes the four product values from the input fields.
2. Applies the saved scaler to those values.
3. Uses the saved KMeans model to predict a cluster.
4. Converts the cluster ID into a business label.
5. Shows a stock-planning suggestion for that label.

For a simple demonstration input, I can enter:

- Monthly sales frequency: **3.5**
- Average unit value: **65**
- Supplier lead time: **13 days**
- Shelf life: **335 days**

These are example values, not rules for assigning a group. The model's prediction depends on all four features and on the saved model.

## Running the Project

From the project directory, I can start the app with:

```bash
./.venv/bin/streamlit run app.py
```

I can open `notebooks/warehouse_clustering.ipynb` to review and run the complete workflow, from data generation through training and evaluation. The saved model artifacts are:

- `models/scaler.pkl`
- `models/kmeans_model.pkl`
- `models/cluster_labels.json`

## Limitations and Responsible Use

The dataset is synthetic, so the results demonstrate the workflow and should not be treated as validated warehouse advice. The model also has no explicit seasonality feature. A product can look slow during an off-season period and still have strong demand at another time of year.

For that reason, a warehouse manager should check historical demand from comparable seasons and use business judgment before reducing stock or discontinuing a product. The output is a decision-support suggestion, not an automatic inventory decision.

## Closing

To summarize, I created product-level features from a transaction ledger, scaled them, and used KMeans to form three groups. I interpreted the groups by their mean monthly sales frequency, saved the trained artifacts, and connected them to a Streamlit app for interactive predictions. The main caveats are that the data is synthetic and that seasonality is not modeled.

## Likely Viva Questions

### Why is this an unsupervised-learning problem?

There are no known target labels for products. KMeans discovers groups from feature similarity rather than learning from labeled examples.

### Why did you choose three clusters?

The business objective asks for three velocity groups: Fast, Moderate, and Slow Movers. I set KMeans to three clusters to match that objective.

### Why do you scale the features?

The features use different units and ranges. Standardization puts them on comparable scales so that distance-based clustering is not dominated by large-valued features.

### What does a cluster ID such as 0 mean?

It is an internal identifier assigned by KMeans. I map it to a business label after inspecting the cluster profiles; the ID itself has no fixed meaning.

### How do you know which group is Fast Movers?

I calculate the mean monthly sales frequency for each cluster and assign Fast Movers to the cluster with the highest mean. The other two labels follow in descending order.

### What does the silhouette score tell you?

It summarizes how close observations are to their own cluster compared with other clusters. A higher score generally suggests better separation, but it is only one diagnostic and does not establish business usefulness by itself.

### What would you improve next?

I would test the approach on real warehouse data, validate the groups with warehouse staff, and add features that capture seasonality and demand trends over time.
