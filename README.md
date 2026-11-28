# California Home Price Prediction

Predicting the sale price of California single-family homes from MLS sold records, built during the IDX Exchange Data Science Internship.

The model can value **any** single-family address, whether or not it is on the market. It uses only information known about a property before it sells, so list price, days on market and other listing-process fields are never inputs.

**Best model:** a 50/50 blend of LightGBM and XGBoost (gradient boosting) with school district features. On April 2026 sales it has a **7.06% median error** (95% CI 6.90–7.23%, R² 0.922), and **63.6%** of its estimates land within 10% of the actual sale price. It is served in a [Streamlit app](#the-app-week-9) that values a home from an address.

![Error metrics for every model on the April 2026 test set](figures/06_evaluation/metrics_by_model.png)
*Median and mean error, R² and hit rate for every model on April 2026 test homes.*

## Results

All models are trained on January 2025 – March 2026 sales and tested once on April 2026 (12,175 homes).

| Model | Median error (MdAPE) | R² | Within 10% of sale price |
| --- | --- | --- | --- |
| Reference: median price of nearby sales (no model) | 12.0% | 0.707 | 43.8% |
| Reference: nearby price per sq ft × living area (no model) | 12.7% | 0.861 | 40.5% |
| Linear Regression (baseline) | 8.6% | 0.889 | 56.2% |
| Decision Tree | 9.0% | 0.886 | 54.0% |
| Random Forest | 7.5% | 0.906 | 61.2% |
| XGBoost | 7.16% | 0.919 | 63.2% |
| LightGBM | 7.12% | 0.923 | 63.5% |
| **LightGBM + XGBoost blend** | **7.06%** | **0.922** | **63.6%** |

- **The ranking is stable.** It is the same on every metric and at three earlier test months (January–March 2026), so it is not specific to April.
- **Gradient boosting is the biggest gain after the Random Forest.** The blend is 0.47 points ahead of the Random Forest (95% CI 0.31–0.62), and median bias shrinks from −1.4% to −0.6%. Hyperparameters and blend weights were tuned on the validation months only.
- **School district features help only slightly** (about 0.05 points). ZIP, city and nearby sales already describe location in fine detail.
- **Mean error (MAPE, 10.2%) is about 1.45× the median** for every model. Most homes are valued within a few percent, but a small tail is missed by 30% or more.

### Where the model is accurate

| Segment | Best | Worst |
| --- | --- | --- |
| Sale price | $450K–$910K: 5.5–5.9% | $2.3M+: 11.4% |
| Home age | 0–10 years: 5.0% | over 70 years: 9.2% |
| Living area | 1,500–2,000 sq ft: 6.4% | 3,500+ sq ft: 10.4% |
| Distance to nearby sales | closest fifth: 6.1% | farthest fifth: 8.5% |
| County | Riverside 5.7%, San Bernardino 5.8% | Alameda 10.0% |

The model is reliable for typical homes ($450K–$1.1M, under 50 years old, with nearby sales). Luxury, very old, very small or isolated homes need a wider range. Condition and renovations are not in the data, which likely explains much of the error on older homes.

Full metrics with confidence intervals are in [`results/metrics_summary.csv`](results/metrics_summary.csv), and breakdowns by segment in [`results/metrics_by_segment.csv`](results/metrics_by_segment.csv).

## Approach

- **Data:** 28 months of California Regional MLS (CRMLS) sold records, January 2024 – April 2026: 615,707 sales, of which 309,735 are single-family homes.
- **Cleaning:** removes duplicate sales, homes outside California and impossible values, then price outliers. Outlier cutoffs are learned from training data only.
- **Features:** size, bedrooms, bathrooms, lot size, age, parking, HOA fee, pool, view, fireplace, location (coordinates, county, city, ZIP) and season. Three neighborhood features summarize the 10 nearest sales from the 12 months before each home's sale.
- **School districts:** each home's coordinates are matched to the California Department of Education 2024–25 district boundaries. This adds its elementary and high school district (blank in the MLS for a third of homes) and district attributes such as enrollment density. Race and ethnicity fields are deliberately excluded.
- **Target:** log of sale price, since prices are heavily right-skewed.
- **Validation:** split by time, not at random. The training window, hyperparameters and blend weights were all chosen on January–March 2026, and April was scored once.
- **Evaluation:** median absolute percentage error (MdAPE) is the headline metric, following standard automated valuation model (AVM) practice. MAPE, R², hit rates and bootstrap confidence intervals are reported alongside it.

## The app (Week 9)

![The price estimator app valuing a real April 2026 sale](figures/07_app/app_demo_screenshot.png)

[`app.py`](app.py) is a Streamlit app that estimates the sale price of any California single-family home.

1. **Location:** a street address (looked up with the free US Census Bureau geocoder), coordinates, or a real April 2026 sale as a demo.
2. **Home details:** living area, bedrooms, bathrooms and lot size, plus optional extras. Anything left blank is filled with a typical value, as in training.
3. **Estimate:** the app builds the same inputs the models were trained on and averages the LightGBM and XGBoost predictions.

Alongside the price it shows an 80% likely range, the nearby sales used on a map and in a table, and warnings for homes above $2.3M or in areas with few recent sales.

[`py/check_app.py`](py/check_app.py) runs the app's feature code on 1,500 April 2026 sales and confirms its inputs and predictions match training ([`results/week9_app_check.json`](results/week9_app_check.json)).

## Weekly progress

| Week | Work | Where |
| --- | --- | --- |
| 1 | Dataset access and key columns | [`docs/week1_dataset_access_and_key_columns.docx`](docs/week1_dataset_access_and_key_columns.docx) |
| 2 | Data exploration | [`notebooks/01_exploration.ipynb`](notebooks/01_exploration.ipynb) |
| 3 | Cleaning, feature building, train/test split | [`notebooks/02_preprocessing.ipynb`](notebooks/02_preprocessing.ipynb) |
| 4 | Linear Regression baseline | [`notebooks/03_baseline_model.ipynb`](notebooks/03_baseline_model.ipynb) |
| 5 | Decision Tree and Random Forest | [`notebooks/04_model_comparison.ipynb`](notebooks/04_model_comparison.ipynb) |
| 6 | Engineered features and the school district layer | [`notebooks/04b_feature_engineering.ipynb`](notebooks/04b_feature_engineering.ipynb) |
| 7 | Gradient boosting (LightGBM, XGBoost), tuning and blending | [`notebooks/05_advanced_models.ipynb`](notebooks/05_advanced_models.ipynb) |
| 8 | Evaluation: MAPE, MdAPE, error by price band and segment | [`notebooks/06_evaluation.ipynb`](notebooks/06_evaluation.ipynb) |
| 9 | Price estimator app | [`app.py`](app.py), [`py/check_app.py`](py/check_app.py) |

## Repository layout

| Path | Contents |
| --- | --- |
| `app.py` | Streamlit price estimator |
| `notebooks/` | One notebook per week |
| `py/` | Shared code: cleaning and features (`preprocessing.py`), modeling helpers (`modeling.py`), school district join (`feature_engineering.py`), data rebuild (`build_processed.py`) and the app check (`check_app.py`) |
| `processed/` | Model-ready training (155,216 rows) and test (12,175 rows) data, preprocessing settings, and the school district for every home |
| `models/` | Saved Linear Regression, Decision Tree, LightGBM and XGBoost pipelines (the Random Forest, ~190 MB, is rebuilt by the Week 5 notebook) |
| `results/` | Metrics, backtests, error breakdowns and test-set predictions |
| `figures/` | Charts from each notebook and the app screenshot |
| `docs/` | Written notes |

## Running it

Requires Python 3.10 or later.

```
pip install -r requirements.txt
```

`processed/train.csv` and `processed/test.csv` are included, so models can be trained without the raw data. The raw CRMLS files are not included; they are provided to IDX Exchange interns.

The app and the Week 4–7 notebooks need `processed/sold_sfr_clean.csv`, which is too large to commit. Put the `CRMLSSold*.csv` files in a `csv/` folder and run:

```
python3 py/build_processed.py
```

The app also needs the *California School District Areas 2024-25* GeoJSON (45 MB), a public download from the California Department of Education. Save it in the top-level folder. Then run:

```
streamlit run app.py
```

The first launch takes 30–60 seconds; later launches start in a few seconds. The Week 7 notebook takes about 85 minutes (mostly tuning); the Week 8 notebook runs in under a minute.
