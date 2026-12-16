from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
FEATURES = [
    "monthly_sales_frequency",
    "avg_unit_value",
    "supplier_lead_time_days",
    "shelf_life_days",
]


def validate_product_input(values: dict[str, float], metadata: dict) -> pd.DataFrame:
    if metadata.get("feature_names") != FEATURES:
        raise ValueError("Model metadata feature order is incompatible.")
    row = {}
    for feature in FEATURES:
        if feature not in values:
            raise ValueError(f"Missing input feature: {feature}")
        value = float(values[feature])
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{feature} must be a finite, non-negative number.")
        row[feature] = value
    return pd.DataFrame([row], columns=FEATURES)


def centroid_distances(model, transformed_input: np.ndarray) -> np.ndarray:
    transformed_input = np.asarray(transformed_input)
    if transformed_input.ndim == 1:
        transformed_input = transformed_input.reshape(1, -1)
    differences = transformed_input[:, np.newaxis, :] - model.cluster_centers_[np.newaxis, :, :]
    distances = np.linalg.norm(differences, axis=2)
    return distances[0] if distances.shape[0] == 1 else distances


@st.cache_resource
def load_artifacts():
    pipeline = joblib.load(ROOT / "models" / "preprocessing_pipeline.pkl")
    model = joblib.load(ROOT / "models" / "kmeans_model.pkl")
    with open(ROOT / "models" / "cluster_labels.json", "r", encoding="utf-8") as handle:
        labels = json.load(handle)
    with open(ROOT / "models" / "model_metadata.json", "r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    profiles = pd.read_csv(ROOT / "reports" / "cluster_profiles.csv")
    return pipeline, model, labels, metadata, profiles


def boundary_warning(distances: np.ndarray) -> bool:
    ordered = np.sort(np.asarray(distances, dtype=float))
    if len(ordered) < 2:
        return False
    nearest_gap = float(ordered[1] - ordered[0])
    scale = max(float(ordered[0]), float(ordered.mean()), 1e-12)
    return nearest_gap / scale <= 0.10


st.set_page_config(
    page_title="Warehouse Product Velocity Analyzer",
    page_icon="📦",
    layout="wide",
)

st.title("Warehouse Product Velocity Analyzer")
st.caption("Case Study 159 | Machine Learning Fundamentals | CO4")
st.divider()

try:
    pipeline, model, cluster_labels, metadata, profiles = load_artifacts()
except FileNotFoundError as exc:
    st.error("Model artifacts are missing. Run the cells in notebooks/warehouse_clustering.ipynb to train and save them.")
    st.stop()
except Exception as exc:
    st.error(f"Could not load model artifacts: {exc}")
    st.stop()

if metadata.get("feature_names") != FEATURES or model.n_clusters != 3:
    st.error("The saved model metadata or cluster count is incompatible with this application.")
    st.stop()

with st.sidebar:
    st.header("Model status")
    st.success("Model artifacts loaded")
    st.write(f"Preprocessing: `{metadata['preprocessing']}`")
    st.write("Final cluster count: 3")
    st.warning(
        "Seasonal products should be reviewed using comparable historical seasonal periods. "
        "This model does not explicitly detect seasonality."
    )

st.header("Product attributes")
left, right = st.columns(2)
with left:
    monthly_sales_frequency = st.number_input(
        "Monthly sales frequency (transactions per month)",
        min_value=0.0,
        value=2.0,
        step=0.1,
        format="%.2f",
    )
    avg_unit_value = st.number_input(
        "Average unit value",
        min_value=0.0,
        value=50.0,
        step=1.0,
        format="%.2f",
    )
with right:
    supplier_lead_time = st.number_input(
        "Supplier lead time (days)",
        min_value=0.0,
        value=14.0,
        step=1.0,
        format="%.1f",
    )
    shelf_life = st.number_input(
        "Shelf life (days)",
        min_value=0.0,
        value=365.0,
        step=1.0,
        format="%.1f",
    )

if st.button("Predict velocity group", type="primary"):
    try:
        input_data = validate_product_input(
            {
                "monthly_sales_frequency": monthly_sales_frequency,
                "avg_unit_value": avg_unit_value,
                "supplier_lead_time_days": supplier_lead_time,
                "shelf_life_days": shelf_life,
            },
            metadata,
        )
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    transformed = pipeline.transform(input_data)
    cluster_id = int(model.predict(transformed)[0])
    label = cluster_labels[str(cluster_id)]
    suggestions = {
        "Fast Movers": "Keep accessible storage placement and monitor replenishment regularly.",
        "Moderate Movers": "Maintain balanced stock holding and perform periodic reviews.",
        "Slow Movers": "Review ageing stock and consider transfer or markdown only after seasonal and lead-time review.",
    }
    suggestion = suggestions[label]

    distances = centroid_distances(model, transformed)
    col_result, col_suggestion = st.columns(2)
    with col_result:
        st.success(f"Predicted cluster ID: {cluster_id}")
        st.success(f"Business-readable group: {label}")
    with col_suggestion:
        st.warning(f"Stock-holding suggestion: {suggestion}")

    if boundary_warning(distances):
        st.warning("This product is close to a cluster boundary. Manual review is recommended.")

    st.subheader("Centroid distances")
    distance_frame = pd.DataFrame({
        "cluster_id": [int(i) for i in range(model.n_clusters)],
        "business_label": [cluster_labels[str(i)] for i in range(model.n_clusters)],
        "distance": distances,
    }).sort_values("distance")
    st.dataframe(distance_frame, use_container_width=True)
    st.caption(
        "Distances are computed in the fitted transformed feature space. "
        "This is a relative boundary heuristic, not calibrated prediction confidence."
    )

    st.subheader("Relevant cluster profile")
    relevant = profiles.loc[profiles["cluster_id"] == cluster_id]
    st.dataframe(relevant, use_container_width=True)

st.divider()
st.warning(
    "Seasonal products should be reviewed using comparable historical seasonal periods. "
    "This model does not explicitly detect seasonality."
)

with st.expander("Additional model information"):
    st.write("Feature order:")
    st.json(FEATURES)
    st.write("Cluster profiles:")
    st.dataframe(profiles, use_container_width=True)
