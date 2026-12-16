import ast
import json
from pathlib import Path

import joblib
import nbformat
import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "warehouse_clustering.ipynb"


@pytest.fixture(scope="session")
def workflow():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    namespace = {"__name__": "warehouse_notebook_test"}
    for cell in notebook.cells:
        if cell.cell_type == "code" and "workflow_definitions" in cell.metadata.get("tags", []):
            exec(compile(cell.source, str(NOTEBOOK), "exec"), namespace)
    return namespace


@pytest.fixture(scope="session")
def trained(workflow):
    return workflow["run_full_pipeline"]()


def app_helpers():
    tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
    helpers = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"validate_product_input", "centroid_distances", "boundary_warning"}
    ]
    namespace = {
        "np": np,
        "pd": pd,
        "FEATURES": [
            "monthly_sales_frequency",
            "avg_unit_value",
            "supplier_lead_time_days",
            "shelf_life_days",
        ],
    }
    exec(compile(ast.Module(body=helpers, type_ignores=[]), str(ROOT / "app.py"), "exec"), namespace)
    return namespace


def test_dataset_generation_is_reproducible(workflow):
    catalog_a = workflow["generate_catalog"](600, 42)
    catalog_b = workflow["generate_catalog"](600, 42)
    ledger_a = workflow["generate_ledger"](catalog_a, 42)
    ledger_b = workflow["generate_ledger"](catalog_b, 42)
    pd.testing.assert_frame_equal(catalog_a, catalog_b)
    pd.testing.assert_frame_equal(ledger_a, ledger_b)


def test_exactly_600_products_and_date_window(workflow):
    catalog = workflow["generate_catalog"](600, 42)
    ledger = workflow["generate_ledger"](catalog, 42)
    assert catalog["product_id"].nunique() == len(catalog) == 600
    dates = pd.to_datetime(ledger["transaction_date"])
    assert dates.min() >= pd.Timestamp(workflow["OBSERVATION_START"])
    assert dates.max() <= pd.Timestamp(workflow["OBSERVATION_END"])
    assert set(ledger["product_id"]).issubset(set(catalog["product_id"]))


def test_feature_table_retains_zero_transaction_products(workflow):
    catalog = workflow["generate_catalog"](600, 42)
    ledger = workflow["generate_ledger"](catalog, 42)
    features = workflow["build_feature_table"](catalog, ledger)
    assert len(features) == features["product_id"].nunique() == 600
    zero_mask = features["valid_transaction_count"] == 0
    assert zero_mask.sum() > 0
    assert (features.loc[zero_mask, "monthly_sales_frequency"] == 0).all()
    np.testing.assert_allclose(
        features.loc[zero_mask, "avg_unit_value"],
        features.loc[zero_mask, "reference_unit_value"],
    )


def test_monthly_frequency_uses_transaction_count_formula(workflow):
    catalog = workflow["generate_catalog"](600, 42)
    ledger = workflow["generate_ledger"](catalog, 42)
    features = workflow["build_feature_table"](catalog, ledger)
    expected = features["valid_transaction_count"] / 12
    np.testing.assert_allclose(features["monthly_sales_frequency"], expected)


def test_training_matrix_is_finite_and_final_model_has_three_clusters(trained, workflow):
    matrix = trained["features"][workflow["FEATURES"]].to_numpy(dtype=float)
    assert np.isfinite(matrix).all()
    assert trained["quality"]["feature_table_row_count"] == 600
    assert trained["selected"]["model"].n_clusters == 3


def test_labels_follow_actual_frequency_profiles(trained):
    profiles = trained["profiles"]
    ranked = profiles.sort_values("mean_monthly_sales_frequency")
    assert ranked["business_label"].tolist() == [
        "Slow Movers", "Moderate Movers", "Fast Movers"
    ]
    assert set(trained["labels"].values()) == {
        "Fast Movers", "Moderate Movers", "Slow Movers"
    }


def test_saved_mapping_metadata_and_predictions_match(trained, workflow):
    with open(ROOT / "models" / "cluster_labels.json", encoding="utf-8") as handle:
        labels = json.load(handle)
    with open(ROOT / "models" / "model_metadata.json", encoding="utf-8") as handle:
        metadata = json.load(handle)
    assert set(labels) == {"0", "1", "2"}
    assert metadata["feature_names"] == workflow["FEATURES"]

    pipeline = joblib.load(ROOT / "models" / "preprocessing_pipeline.pkl")
    model = joblib.load(ROOT / "models" / "kmeans_model.pkl")
    sample = trained["features"][workflow["FEATURES"]].iloc[:20]
    original = trained["selected"]["model"].predict(
        trained["selected"]["pipeline"].transform(sample)
    )
    reloaded = model.predict(pipeline.transform(sample))
    np.testing.assert_array_equal(original, reloaded)


def test_streamlit_helpers_validate_inputs_and_distances(trained, workflow):
    helpers = app_helpers()
    metadata = trained["metadata"]
    values = {feature: 1.0 for feature in workflow["FEATURES"]}
    valid = helpers["validate_product_input"](values, metadata)
    assert list(valid.columns) == workflow["FEATURES"]

    for bad in (-1.0, np.nan, np.inf, -np.inf):
        invalid = dict(values)
        invalid["monthly_sales_frequency"] = bad
        with pytest.raises(ValueError):
            helpers["validate_product_input"](invalid, metadata)
    with pytest.raises(ValueError):
        helpers["validate_product_input"]({}, metadata)

    pipeline = joblib.load(ROOT / "models" / "preprocessing_pipeline.pkl")
    model = joblib.load(ROOT / "models" / "kmeans_model.pkl")
    transformed = pipeline.transform(valid)
    distances = helpers["centroid_distances"](model, transformed)
    assert distances.shape == (3,)
    assert np.isfinite(distances).all() and (distances >= 0).all()


def test_boundary_warning_heuristic():
    boundary_warning = app_helpers()["boundary_warning"]
    assert boundary_warning(np.array([1.0, 1.05, 4.0]))
    assert not boundary_warning(np.array([1.0, 3.0, 5.0]))
