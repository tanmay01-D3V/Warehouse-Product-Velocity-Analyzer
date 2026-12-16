# Viva Preparation — Warehouse Product Velocity Groups

## 1-minute explanation

This project creates 600 synthetic warehouse products and a 12-month transaction ledger, engineers four features for each product, and uses three-cluster K-Means segmentation. Monthly sales frequency is the valid sales transaction count divided by 12, not quantity sold divided by months. We compare five preprocessing configurations, evaluate stability with ARI, and map the fitted clusters to Fast, Moderate, and Slow Movers by actual mean monthly frequency. The saved pipeline and model are reused by Streamlit. It is a relative segmentation tool, not a demand forecast or reorder-quantity system.

## Implemented concepts

### Monthly sales frequency
- **Definition:** Count of valid sales transactions divided by 12.
- **Why it matters:** Transaction frequency measures how often a product sells, unlike total quantity.
- **Use here:** The four-feature table has one row per catalog product.
- **Likely question:** How is it different from average monthly quantity?
- **Answer:** This project measures transaction frequency; average quantity is a descriptive KPI only.

### Synthetic data
- **Definition:** Reproducible illustrative records generated with fixed seed 42.
- **Why it matters:** The project can run without private warehouse data.
- **Use here:** Catalog and overlapping log-normal demand intensities feed a Poisson transaction generator.
- **Likely question:** Are these real warehouse results?
- **Answer:** No. They are synthetic and should not be treated as real evidence.

### Left join and fallback
- **Definition:** Catalog products are preserved while transaction aggregates are joined.
- **Why it matters:** Products with no transactions must not disappear.
- **Use here:** Zero counts receive a zero frequency and catalog reference unit value fallback.
- **Likely question:** How are zero-transaction products handled?
- **Answer:** They remain in the 600-row table.

### StandardScaler
- **Definition:** Centers features and scales by standard deviation.
- **Why it matters:** K-Means uses Euclidean distance.
- **Use here:** One compared preprocessing candidate.

### RobustScaler
- **Definition:** Centers with median and scales using IQR.
- **Why it matters:** It is less sensitive to extreme observations.
- **Use here:** It was the selected final preprocessing configuration.

### Log1p transformation
- **Definition:** `log(1+x)` for non-negative frequency.
- **Why it matters:** Compresses a skewed frequency distribution.
- **Use here:** Compared with both StandardScaler and RobustScaler.

### Yeo-Johnson
- **Definition:** Power transformation that handles positive and non-negative distributions.
- **Why it matters:** It can reduce skew and approximate symmetry.
- **Use here:** Compared as a preprocessing candidate.

### K-Means
- **Definition:** Iterative partitioning algorithm minimizing within-cluster squared distances.
- **Why it matters:** It separates products in transformed feature space.
- **Use here:** Three clusters, k-means++ initialization, n_init=20, max_iter=300, seed 42.

### Inertia
- **Definition:** Sum of squared distances to assigned cluster centers.
- **Why it matters:** It measures within-cluster compactness.
- **Use here:** Reported diagnostically and under each comparable transformed representation.

### Silhouette
- **Definition:** Cohesion and separation measure from -1 to +1.
- **Why it matters:** Higher values generally indicate better separation.
- **Use here:** Compared across preprocessing candidates.

### Davies-Bouldin
- **Definition:** Ratio of within-cluster scatter to between-cluster separation; lower is generally better.

### Calinski-Harabasz
- **Definition:** Ratio of between-cluster dispersion to within-cluster dispersion; higher is generally better.

### ARI
- **Definition:** Permutation-invariant agreement between partitions.
- **Why it matters:** It measures random-initialization consistency.
- **Use here:** Ten seeds are compared against the reference seed partition.

### PCA
- **Definition:** Linear projection for dimensional visualization.
- **Why it matters:** It summarizes four dimensions in two plotted axes.
- **Use here:** Visualization only; K-Means remains trained on four features.

### Centroid distances
- **Definition:** Euclidean distance from a product to each fitted centroid in transformed space.
- **Why it matters:** It explains relative proximity and boundary risk.
- **Use here:** Streamlit displays all three distances.

### Boundary warning
- **Definition:** A heuristic that warns when the nearest centroid distances are close.
- **Why it matters:** It prompts manual review.
- **Limitation:** It is not a calibrated probability.

## Likely viva questions

1. **What is unsupervised learning?** It finds structure without training targets.
2. **Why K-Means?** It is simple, interpretable, and suited to Euclidean feature segmentation.
3. **Why exactly three clusters?** The assignment requires Fast, Moderate, and Slow Movers.
4. **Does K=3 prove three natural clusters?** No. It is a required business partition.
5. **Why scale features?** Unequal units and ranges would otherwise distort Euclidean distances.
6. **Why RobustScaler?** It is less influenced by extreme observations.
7. **How did you choose the final preprocessing?** Separation, stability, cluster balance, and interpretability.
8. **What is n_init?** The number of initialization attempts.
9. **Why k-means++?** It spreads initial centroids more effectively.
10. **What is max_iter?** The maximum Lloyd iteration count per run.
11. **What is inertia?** Within-cluster sum of squared distances.
12. **Can inertia compare transformations?** It is not directly comparable across unlike transformed feature spaces.
13. **What is silhouette range?** -1 to +1.
14. **What is a good silhouette?** There is no universal threshold; higher generally means better.
15. **What is Davies-Bouldin?** A separation-versus-scatter ratio; lower is generally better.
16. **What is Calinski-Harabasz?** A between-versus-within dispersion ratio; higher is generally better.
17. **What is ARI?** A permutation-invariant partition agreement metric.
18. **Why use multiple seeds?** To test stability.
19. **What does a high ARI mean?** Partitions are similar despite initialization changes.
20. **What is cluster leakage?** Including the answer or generated category in training.
21. **Did you avoid target leakage?** Yes. The model trains only on four features.
22. **What are zero-transaction products?** Catalog products with no ledger sales in the window.
23. **How are they retained?** The catalog is the left side of the feature aggregation.
24. **What fallback unit value is used?** Catalog reference unit value.
25. **What are valid sales transactions?** Ledger records inside the window with valid product IDs and positive unit values.
26. **Why 12 calendar months?** The observation window is Jan–Dec 2024.
27. **What is Poisson generation?** A count process for transaction totals.
28. **Why log-normal demand intensity?** It creates heterogeneous positive, overlapping demand rates.
29. **How are cluster labels assigned?** Sort by actual mean monthly sales frequency.
30. **Can label mapping change with reruns?** The mapping is derived each run and saved with the model.
31. **What does Fast Movers mean?** A relative high-frequency segment.
32. **What does Slow Movers mean?** A relative low-frequency segment.
33. **Can it calculate safety stock?** No.
34. **Can it forecast demand?** No.
35. **Can it detect seasonality?** No.
36. **What warning is shown?** Seasonal products should use comparable historical periods.
37. **What is a centroid?** The mean position of assigned observations in transformed feature space.
38. **How are centroid distances used?** For relative proximity diagnostics.
39. **What is the boundary heuristic?** Close nearest centroid distances trigger manual review.
40. **Why is PCA used?** To visualize high-dimensional clusters in two dimensions.
41. **Does PCA train the model?** No.
42. **How are artifacts persisted?** Pipeline and model are saved with joblib.
43. **What does the metadata contain?** Feature order, units, seed, parameters, metrics, and versions.
44. **How is Streamlit validation implemented?** It rejects negative and non-finite values and incompatible metadata.
45. **How are predictions verified?** Reloaded predictions are compared with in-memory predictions.
46. **What tests run?** 600-row checks, formula checks, fallback, artifacts, labels, invalid input, and centroid tests.
47. **What are the outlier rules?** IQR diagnostics identify possible outliers but no clear data-quality error removes them.
48. **Why preserve outliers?** They may represent plausible high-value or high-frequency observations.
49. **What are this project's limitations?** Synthetic data, no seasonality feature, relative clusters, and no operational quantity optimization.

## Direct Notion update status

Direct Notion editing is unavailable in this environment. Use this file as the complete offline viva content and update the existing page without creating a duplicate.
