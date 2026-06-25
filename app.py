from __future__ import annotations

import numpy as np
import pandas as pd

import streamlit as st

from config import get_config
from formatting import format_inr, usd100k_to_inr
from pipeline import (
    XGBOOST_AVAILABLE,
    add_engineered_features,
    clip_features,
    load_data,
    log_transform_skewed_features,
    prepare_xy,
    remove_target_outliers_iqr,
    train_xgboost,
)


st.set_page_config(page_title="House Price Dashboard", layout="wide")


@st.cache_resource
def train_cached():
    cfg = get_config()
    if not XGBOOST_AVAILABLE:
        raise RuntimeError("xgboost is not installed. Run: pip install xgboost")

    df = load_data()
    if cfg.remove_target_outliers_iqr:
        df = remove_target_outliers_iqr(df, target="MedHouseVal")

    df = clip_features(df, cfg.clip_caps)
    df = add_engineered_features(df)
    df, transformed_cols = log_transform_skewed_features(df, target="MedHouseVal")

    x, y = prepare_xy(df, target="MedHouseVal")

    # Train on full data for dashboard (simple + stable)
    model, _ = train_xgboost(x, y, x, y, cfg.xgb_params)
    feature_names = list(x.columns)

    return {
        "cfg": cfg,
        "model": model,
        "df": df,
        "x": x,
        "feature_names": feature_names,
        "transformed_cols": transformed_cols,
    }


def preprocess_single_row(raw_row: pd.DataFrame, caps: dict, transformed_cols: list[str]) -> pd.DataFrame:
    row = clip_features(raw_row, caps)
    row = add_engineered_features(row)

    for col in transformed_cols:
        if col in row.columns:
            row[col] = np.log1p(row[col])

    return row


def main():
    st.title("House Price Prediction Dashboard")
    st.caption("California Housing dataset + XGBoost model (prices shown in INR ₹).")

    bundle = train_cached()
    cfg = bundle["cfg"]
    model = bundle["model"]
    df = bundle["df"]
    feature_names = bundle["feature_names"]
    transformed_cols = bundle["transformed_cols"]

    st.sidebar.header("Enter House Features")
    st.sidebar.subheader("Currency")
    usd_to_inr = st.sidebar.slider(
        "USD to INR rate",
        60.0,
        120.0,
        float(cfg.currency.usd_to_inr),
        0.5,
    )
    compact_units = st.sidebar.toggle("Show Lakh/Crore format", value=bool(cfg.currency.use_compact_units))

    med_inc = st.sidebar.slider("Median Income Index", 0.5, 15.0, 5.0, 0.1)
    house_age = st.sidebar.slider("House Age (years)", 1, 52, 20)
    ave_rooms = st.sidebar.slider("Average Rooms per Household", 1.0, 15.0, 5.5, 0.1)
    ave_bedrms = st.sidebar.slider("Average Bedrooms per Household", 0.5, 5.0, 1.1, 0.1)
    population = st.sidebar.slider("Population (block)", 3, 10000, 1500)
    ave_occup = st.sidebar.slider("Average Occupancy", 1.0, 10.0, 3.0, 0.1)
    latitude = st.sidebar.slider("Latitude", 32.5, 42.0, 37.5, 0.01)
    longitude = st.sidebar.slider("Longitude", -124.5, -114.0, -120.0, 0.01)

    raw_row = pd.DataFrame(
        [
            {
                "MedInc": med_inc,
                "HouseAge": house_age,
                "AveRooms": ave_rooms,
                "AveBedrms": ave_bedrms,
                "Population": population,
                "AveOccup": ave_occup,
                "Latitude": latitude,
                "Longitude": longitude,
            }
        ]
    )

    row = preprocess_single_row(raw_row, cfg.clip_caps, transformed_cols)
    row = row.reindex(columns=feature_names)

    pred_log = float(model.predict(row)[0])
    pred_val_100k = float(np.expm1(pred_log))
    pred_inr = usd100k_to_inr(pred_val_100k, usd_to_inr)

    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted Price (INR)", format_inr(pred_inr, compact=compact_units))
    c2.metric("Model Output (log scale)", f"{pred_log:.4f}")
    c3.metric(
        "Approx Range (+/- 10%)",
        f"{format_inr(pred_inr*0.9, compact=compact_units)} - {format_inr(pred_inr*1.1, compact=compact_units)}",
    )

    st.caption(
        "Note: MedHouseVal is in USD $100k units in the original dataset; displayed here after converting to INR."
    )

    with st.expander("Show input row used for prediction"):
        label_map = {
            "MedInc": "Median Income Index",
            "HouseAge": "House Age (years)",
            "AveRooms": "Avg Rooms/Household",
            "AveBedrms": "Avg Bedrooms/Household",
            "Population": "Population",
            "AveOccup": "Avg Occupancy",
            "Latitude": "Latitude",
            "Longitude": "Longitude",
            "RoomsPerPerson": "Rooms per Person",
            "BedsToRoomsRatio": "Bedroom-to-Room Ratio",
            "PopDensity": "Population Density Proxy",
            "IncomePerRoom": "Income per Room",
            "CoastalProximity": "Coastal Proximity Proxy",
        }
        st.dataframe(row.rename(columns=label_map))

    st.subheader("Top Feature Importances (XGBoost)")
    importances = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False).head(15)
    st.bar_chart(importances)

    st.subheader("Graphs")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**1) Target distribution (INR)**")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.hist(df["MedHouseVal"] * 100_000 * usd_to_inr, bins=50, edgecolor="white", alpha=0.85)
        ax.set_xlabel("House value (INR)")
        ax.set_ylabel("Count")
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)

    with col_b:
        st.markdown("**2) Correlation heatmap**")
        import seaborn as sns
        import matplotlib.pyplot as plt

        corr = df.corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
        st.pyplot(fig, clear_figure=True)

    st.markdown("**3) Location vs Price (scatter)**")
    fig, ax = plt.subplots(figsize=(12, 5))
    sc = ax.scatter(
        df["Longitude"],
        df["Latitude"],
        c=df["MedHouseVal"] * 100_000 * usd_to_inr,
        s=4,
        alpha=0.35,
        cmap="viridis",
    )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("House value (INR)")
    st.pyplot(fig, clear_figure=True)


if __name__ == "__main__":
    main()

