import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Warehouse Product Velocity Analyzer",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Simple custom CSS without complex @import
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fira+Sans:wght@300;400;500;600;700&family=Fira+Code:wght@400;500;600;700&display=swap');

* { box-sizing: border-box; }
.main .block-container { padding-top: 2rem; padding-bottom: 2rem; font-family: 'Fira Sans', sans-serif; }
h1, h2, h3 { font-family: 'Fira Sans', sans-serif; font-weight: 600; color: #1E293B; }
h1 { font-size: 2rem; margin-bottom: 0.5rem; }
h2 { font-size: 1.5rem; margin-top: 1.5rem; margin-bottom: 0.75rem; border-bottom: 2px solid #E2E8F0; padding-bottom: 0.375rem; }

.stButton > button {
    font-family: 'Fira Sans', sans-serif;
    font-size: 1rem;
    font-weight: 500;
    padding: 0.5rem 1rem;
    border-radius: 0.5rem;
    border: none;
    cursor: pointer;
    transition: all 0.2s ease;
}
.stButton > button:hover { transform: translateY(-1px); box-shadow: 0 4px 12px rgba(0,0,0,0.1); }

/* Keep input labels readable in both light and dark Streamlit themes */
.stNumberInput > label[data-testid="stWidgetLabel"] {
    font-weight: 500;
    font-size: 0.875rem;
    margin-bottom: 0.25rem;
}
.stNumberInput > div > div > input {
    font-family: 'Fira Code', monospace;
    font-size: 1rem;
    border-radius: 0.375rem;
    border: 1px solid transparent;
    height: 38px;
}
.stNumberInput > div > div > input:focus {
    border-color: #2563EB;
    box-shadow: 0 0 0 2px rgba(37,99,235,0.1);
}

.stSuccess {
    background-color: #D1D5DB;
    border: 1px solid #9CA3AF;
    color: #1E293B;
    padding: 0.75rem;
    border-radius: 0.5rem;
    margin: 0.5rem 0;
}
.stWarning {
    background-color: #FEF3C7;
    border: 1px solid #F59E0B;
    color: #92400E;
    padding: 0.75rem;
    border-radius: 0.5rem;
    margin: 0.5rem 0;
}
.stInfo {
    background-color: #E0F2FE;
    border: 1px solid #0891B2;
    color: #0891B2;
    padding: 0.75rem;
    border-radius: 0.5rem;
    margin: 0.5rem 0;
}

@media (prefers-reduced-motion: reduce) {
    * { transition: none !important; animation: none !important; }
}

.stButton > button:focus-visible,
.stNumberInput > div > div > input:focus-visible {
    outline: 2px solid #2563EB;
    outline-offset: 2px;
}
</style>
""", unsafe_allow_html=True)

# App Header
st.title("🏢 Warehouse Product Velocity Analyzer")
st.caption("Machine Learning-Based Product Segmentation for Intelligent Stock Planning")
st.caption("Case Study 159 • Machine Learning Fundamentals • CO4")
st.divider()

# Sidebar
with st.sidebar:
    st.header("Model Information")
    try:
        scaler = joblib.load('models/scaler.pkl')
        kmeans = joblib.load('models/kmeans_model.pkl')
        with open('models/cluster_labels.json', 'r') as f:
            cluster_labels = json.load(f)
        st.success("Model artifacts loaded ✓")
        st.info(f"Number of clusters: {kmeans.n_clusters}")
        st.write("Features used:")
        st.write("• Monthly sales frequency")
        st.write("• Average unit value")
        st.write("• Supplier lead time (days)")
        st.write("• Shelf life (days)")
    except FileNotFoundError:
        st.error("Missing model files.")
        st.stop()

    st.divider()
    st.warning(
        "⚠️ **Seasonal Product Caution**: Products with low monthly sales frequency during off-season periods "
        "may experience high demand during specific seasons. Discontinuation decisions should not be based "
        "solely on off-season cluster assignments. Historical seasonal demand should be considered separately."
    )

# Product Input Panel
st.header("Product Attributes Input")
col1, col2 = st.columns(2, gap="medium")

with col1:
    monthly_sales_freq = st.number_input(
        "Monthly Sales Frequency",
        min_value=0.0, value=0.0, step=0.1, format="%.1f",
        help="Number of units sold per month on average"
    )
    avg_unit_value = st.number_input(
        "Average Unit Value ($)",
        min_value=0.0, value=0.0, step=0.5, format="%.2f",
        help="Average price per unit"
    )

with col2:
    supplier_lead_time = st.number_input(
        "Supplier Lead Time (days)",
        min_value=0, value=7, step=1,
        help="Average number of days for supplier delivery"
    )
    shelf_life = st.number_input(
        "Shelf Life (days)",
        min_value=0, value=365, step=1,
        help="Product shelf life in days"
    )

# Predict button
st.divider()
predict_btn = st.button("Predict Velocity Group", type="primary")

# Prediction Area
if predict_btn:
    scaler = joblib.load('models/scaler.pkl')
    kmeans = joblib.load('models/kmeans_model.pkl')
    with open('models/cluster_labels.json', 'r') as f:
        cluster_labels = json.load(f)

    input_data = pd.DataFrame({
        'monthly_sales_frequency': [monthly_sales_freq],
        'avg_unit_value': [avg_unit_value],
        'supplier_lead_time_days': [supplier_lead_time],
        'shelf_life_days': [shelf_life]
    })

    input_scaled = scaler.transform(input_data)
    predicted_cluster = kmeans.predict(input_scaled)[0]
    predicted_label = cluster_labels.get(str(predicted_cluster), 'Unknown')

    suggestions = {
        'Fast Movers': {
            'icon': '🚀', 'title': 'Fast Movers',
            'background': '#D1F2EB', 'border': '#10B981',
            'suggestion': 'Position products near the dispatch area. Maintain sufficient stock levels and monitor replenishment regularly. Consider supplier lead time when determining buffer stock.',
            'type': 'success'
        },
        'Moderate Movers': {
            'icon': '⚖️', 'title': 'Moderate Movers',
            'background': '#BFDBFE', 'border': '#3B82F6',
            'suggestion': 'Maintain balanced inventory. Perform periodic stock reviews. Monitor demand changes. Avoid unnecessary overstocking.',
            'type': 'info'
        },
        'Slow Movers': {
            'icon': '🐢', 'title': 'Slow Movers',
            'background': '#FEE2E2', 'border': '#EF4444',
            'suggestion': 'Review ageing inventory. Identify excess stock. Reduce unnecessary replenishment. Consider transfer, markdown, or discontinuation review where justified.',
            'type': 'warning'
        }
    }

    if predicted_label in suggestions:
        suggestion = suggestions[predicted_label]
    else:
        suggestion = suggestions['Slow Movers']

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown(f'''
        <div style="
            background: {suggestion['background']};
            border-left: 5px solid {suggestion['border']};
            border-radius: 0.75rem;
            padding: 1.5rem;
            text-align: center;
            color: #000000;
        ">
            <h3>{suggestion['icon']} {suggestion['title']}</h3>
            <p><strong>Cluster ID:</strong> {predicted_cluster}</p>
        </div>
        ''', unsafe_allow_html=True)

    with col2:
        st.markdown(f'''
        <div style="
            background: {suggestion['background']};
            border-left: 5px solid {suggestion['border']};
            border-radius: 0.75rem;
            padding: 1.5rem;
            color: #000000;
        ">
            <h4>Stock-Holding Suggestion</h4>
            <p>{suggestion['suggestion']}</p>
        </div>
        ''', unsafe_allow_html=True)

    if suggestion['type'] == 'success':
        st.success(f"✅ **Predicted Velocity Group**: **{predicted_label}**")
        st.success(f"📦 **Stock Recommendation**: {suggestion['suggestion']}")
    elif suggestion['type'] == 'info':
        st.info(f"ℹ️ **Predicted Velocity Group**: **{predicted_label}**")
        st.info(f"📦 **Stock Recommendation**: {suggestion['suggestion']}")
    elif suggestion['type'] == 'warning':
        st.warning(f"⚠️ **Predicted Velocity Group**: **{predicted_label}**")
        st.warning(f"📦 **Stock Recommendation**: {suggestion['suggestion']}")

# Additional Information
with st.expander("Additional Information"):
    st.subheader("Model Features")
    st.write("1. **Monthly Sales Frequency** - How frequently products are sold each month")
    st.write("2. **Average Unit Value** - Mean product price point")
    st.write("3. **Supplier Lead Time** - Average days for supplier delivery")
    st.write("4. **Shelf Life** - Product expiration/limited lifespan in days")

    st.subheader("How the Model Works")
    st.write("1. Products are clustered using KMeans (3 clusters) based on the four features")
    st.write("2. Features are scaled using StandardScaler to ensure equal contribution")
    st.write("3. Cluster IDs are mapped to business labels based on actual monthly sales frequency")
    st.write("4. Stock-holding suggestions are applied as business rules after clustering")

    st.subheader("Dataset Information")
    try:
        prod_df = pd.read_csv('data/warehouse_products.csv')
        st.write(f"Total products in dataset: {len(prod_df)}")
        if 'cluster' not in prod_df.columns:
            feature_cols = [
                'monthly_sales_frequency',
                'avg_unit_value',
                'supplier_lead_time_days',
                'shelf_life_days',
            ]
            prod_df['cluster'] = kmeans.predict(scaler.transform(prod_df[feature_cols]))
        cluster_counts = prod_df.groupby('cluster').size()
        labeled_counts = {
            f"Cluster {cid} ({cluster_labels.get(str(cid), 'Unknown')})": int(count)
            for cid, count in cluster_counts.items()
        }
        st.write("Cluster distribution:")
        st.json(labeled_counts)
    except FileNotFoundError:
        st.write("Dataset not found.")
    except Exception as exc:
        st.warning(f"Could not read dataset information: {exc}")

# Footer
st.divider()
st.caption("""Warehouse Product Velocity Analyzer | Case Study 159 | Machine Learning Fundamentals | 
Generated using Streamlit with professional UI patterns""")