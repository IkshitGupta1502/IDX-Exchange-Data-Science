# California Home Price Prediction

Predicting the sale price of California single-family homes from MLS sold records, built during the IDX Exchange Data Science Internship. The model can value any address, on or off the market. It uses only what is known before a sale, so list price, days on market and other listing fields are never inputs.

**Best model:** a 50/50 blend of LightGBM and XGBoost. On April 2026 sales it has a **7.06% median error** (R² 0.922), and **63.6%** of its estimates are within 10% of the sale price.

![The price estimator app](figures/07_app/app_demo_screenshot.png)

## Results

Trained on January 2025 – March 2026 sales, tested once on April 2026 (12,175 homes).

| Model | Median error (MdAPE) | R² | Within 10% |
| --- | --- | --- | --- |
| No model: median price of nearby sales | 12.0% | 0.707 | 43.8% |
| Linear Regression (baseline) | 8.6% | 0.889 | 56.2% |
| Decision Tree | 9.0% | 0.886 | 54.0% |
| Random Forest | 7.5% | 0.906 | 61.2% |
| XGBoost | 7.16% | 0.919 | 63.2% |
| LightGBM | 7.12% | 0.923 | 63.5% |
| **LightGBM + XGBoost blend** | **7.06%** | **0.922** | **63.6%** |

- The ranking holds on every metric and at three earlier test months, so it is not specific to April. The blend's lead over the Random Forest (0.47 points) is beyond bootstrap noise.
- The school district features help only slightly, because ZIP, city and nearby sales already capture location.
- **Most accurate:** homes priced $450K–$910K (5.5–5.9% median error), built in the last 10 years (5.0%), or with many nearby sales.
- **Least accurate:** homes over $2.3M (11.4%), homes over 70 years old (9.2%), and very large or very small homes. Condition and renovations are not in the data.

All metrics, with confidence intervals and breakdowns by price band, county, size and age, are in [`results/metrics_summary.csv`](results/metrics_summary.csv) and [`results/metrics_by_segment.csv`](results/metrics_by_segment.csv).

## Approach

- **Data:** 309,735 single-family sales from California Regional MLS (CRMLS), January 2024 – April 2026, with duplicates, impossible values and price outliers removed.
- **Features:** size, bedrooms, bathrooms, lot, age, parking, HOA fee, amenities, location (coordinates, ZIP, city, county) and season. They also include the 10 nearest sales from the previous 12 months, and the school district from official state boundaries.
- **Target:** log of sale price.
- **Validation:** split by time, not at random. All settings were chosen on January–March 2026, and April was scored once.

## The app

[`app.py`](app.py) is a Streamlit app. Enter an address (or coordinates) and the home's details, and it returns:

- the blend's estimate
- an 80% likely range
- the nearby sales it compared against, on a map
- warnings when an estimate is less reliable

[`py/check_app.py`](py/check_app.py) confirms that the app builds the same inputs and predictions as training.

## Weekly progress

| Week | Work | Where |
| --- | --- | --- |
| 1 | Dataset access and key columns | [`docs/`](docs/week1_dataset_access_and_key_columns.docx) |
| 2 | Data exploration | [`01_exploration`](notebooks/01_exploration.ipynb) |
| 3 | Cleaning, features, train/test split | [`02_preprocessing`](notebooks/02_preprocessing.ipynb) |
| 4 | Linear Regression baseline | [`03_baseline_model`](notebooks/03_baseline_model.ipynb) |
| 5 | Decision Tree and Random Forest | [`04_model_comparison`](notebooks/04_model_comparison.ipynb) |
| 6 | Engineered features and school districts | [`04b_feature_engineering`](notebooks/04b_feature_engineering.ipynb) |
| 7 | Gradient boosting, tuning and blending | [`05_advanced_models`](notebooks/05_advanced_models.ipynb) |
| 8 | Evaluation by metric and segment | [`06_evaluation`](notebooks/06_evaluation.ipynb) |
| 9 | Price estimator app | [`app.py`](app.py) |

Shared code is in `py/`, saved models in `models/`, data in `processed/`, and outputs in `results/` and `figures/`.

## Running it

```
pip install -r requirements.txt   # Python 3.10+
```

`processed/train.csv` and `processed/test.csv` are included, so the models can be trained without the raw data. The raw CRMLS files are provided only to IDX Exchange interns.

The app needs two files that are not in the repo:

1. `processed/sold_sfr_clean.csv`: put the `CRMLSSold*.csv` files in `csv/` and run `python3 py/build_processed.py`. The Week 4–7 notebooks need this file too.
2. The *California School District Areas 2024-25* GeoJSON, a public download from the California Department of Education. Save it in the top-level folder.

Then run:

```
streamlit run app.py
```
