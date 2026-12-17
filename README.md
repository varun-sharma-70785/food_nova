# FoodNOVA Insight — Interactive Lab

An interactive food-composition analysis application. Upload your own CSV/Excel dataset or retrieve product records from Open Food Facts.

## Run locally (WSL / Linux)

```bash
unzip FoodNOVA-Insight.zip
cd FoodNOVA-Insight
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
streamlit run app.py
```

## Upload dataset format

CSV, XLSX and XLS are accepted. Include a NOVA column with integer values 1, 2, 3 or 4 and at least two numeric nutrient columns. The app recognises common aliases such as `nova`, `processing_group`, `protein`, `protein_g`, `fat`, `carbs`, `sugar`, `fiber`, `sodium`, and `energy_kcal`. Optional columns include product/name, brand and category. Nutrient values should use consistent units, preferably per 100 g or 100 ml. Review the column mapping and data preview after upload.

Example:

```csv
product,nova_group,energy_kcal,proteins_100g,fat_100g,carbohydrates_100g,sugars_100g,sodium_100g
Example food A,1,80,2.0,0.5,15,4,0.02
Example food B,4,450,6.0,20,60,25,0.80
```

These rows are illustrative only, not research observations.

## Interactive analyses

- Dynamic filters for NOVA groups and categories.
- Nutrient explorer with box/violin plots and group summaries.
- User-triggered Kruskal–Wallis tests for a chosen nutrient and across selected nutrients.
- PCA with selectable nutrient features and scaling.
- K-means clustering with adjustable cluster count; NOVA labels are not used to fit clusters.
- Train/test model experiment comparing Logistic Regression, Random Forest and RBF-SVM; adjustable test fraction and Random Forest tree count; macro-F1, accuracy, confusion matrices and Random Forest feature importance.
- Export filtered data, data-quality report, statistical tests and model metrics.

## Deploy free

1. Push this folder to a GitHub repository.
2. Go to https://share.streamlit.io/ and create an app from the repository.
3. Set main file path to `app.py` and deploy.

## Scientific limitations

Open Food Facts is community-contributed and product records are observational. NOVA labels are sourced from the dataset. The app does not prove causal effects of processing. Uploaded datasets must be checked for label validity, unit consistency, sampling bias, missing values and duplicates. ML scores depend on sample size and class balance; they are exploratory, not clinical or regulatory validation.
