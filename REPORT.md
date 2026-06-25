# House Price Prediction Project Report

## Objective
- Build a machine learning model to **predict house prices** from housing and location features.
- Provide **data analytics + visualizations** to understand feature distributions/relationships.
- Present results in **INR (₹)** for easier interpretation in an Indian context.

## Dataset
- **Source**: `sklearn.datasets.fetch_california_housing`
- **Name**: California Housing dataset
- **Rows / Columns**: 20,640 rows × 9 columns (including target)
- **Target**: `MedHouseVal`
  - The original dataset stores target as **USD $100k units**.
  - This project displays prices in **INR** using a configurable USD→INR rate.

## Tech Stack
- **Language**: Python
- **Core libraries**: NumPy, Pandas
- **Machine learning**: scikit-learn, XGBoost
- **Visualization**: Matplotlib, Seaborn
- **Web app/dashboard**: Streamlit

Dependencies are listed in `requirements.txt`.

## Data Analytics & Visualization (Graphs)
The pipeline generates the following graphs as PNG files:

### 1) Target Distribution
Shows the distribution of the target house value.

![Target distribution](01_target_distribution.png)

### 2) Correlation Heatmap
Highlights correlations between numeric features and the target.

![Correlation heatmap](02_correlation_heatmap.png)

### 3) XGBoost Feature Importance
Shows which features the XGBoost model found most important.

![XGBoost feature importance](03_xgb_feature_importance.png)

### 4) Permutation Importance (Test Set)
Measures performance drop when each feature is shuffled.

![Permutation importance](04_permutation_importance.png)

## Data Preparation / Feature Engineering
Implemented in `pipeline.py`:
- **Outlier handling**: optional IQR-based filtering on the target (`remove_target_outliers_iqr`)
- **Feature clipping**: caps extreme values for selected columns (`clip_features`)
- **Engineered features** (`add_engineered_features`):
  - `RoomsPerPerson`
  - `BedsToRoomsRatio`
  - `PopDensity`
  - `IncomePerRoom`
  - `CoastalProximity`
- **Skew handling**: log transform skewed features (threshold-based)
- **Target transform for training**: `y = log1p(MedHouseVal)` and predictions are inverted with `expm1`

## Machine Learning Algorithms Used
This project trains and compares:
- **Ridge Regression (Baseline)** (scikit-learn)
  - Linear model with L2 regularization, used as a strong baseline.
- **XGBoost Regressor** (xgboost)
  - Gradient-boosted decision trees, used as the main high-performing model.

## Model Evaluation Metrics
Computed on the held-out test set:
- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)
- **MAPE** (Mean Absolute Percentage Error)
- **R²** (Coefficient of Determination)

### Latest Results (INR display)
From the most recent pipeline run:
- **Ridge Regression (Baseline)**: RMSE ≈ **INR 45.95 L**, MAE ≈ **INR 33.11 L**, R² ≈ **0.6686**
- **XGBoost Regressor**: RMSE ≈ **INR 32.73 L**, MAE ≈ **INR 21.60 L**, R² ≈ **0.8318**

## Project Structure (Key Files)
- `main.py`: entry point (runs the training pipeline)
- `config.py`: configuration (train/test split, XGBoost params, currency settings)
- `pipeline.py`: data loading, preprocessing, feature engineering, training, evaluation, plotting
- `app.py`: Streamlit dashboard for interactive prediction + analytics
- `formatting.py`: INR formatting + USD($100k) → INR conversion helpers

## How to Run
### 1) Install dependencies

```bash
pip install -r requirements.txt
```

### 2) Run the training + analytics pipeline (generates graphs)

```bash
python main.py
```

### 3) Run the Streamlit dashboard

```bash
streamlit run app.py
```

## Notes / Limitations
- This dataset is **California-specific**; INR conversion is a display layer and does not make the data “Indian real estate”.
- For an India-specific model, replace `load_data()` with an Indian housing dataset and update feature definitions accordingly.

