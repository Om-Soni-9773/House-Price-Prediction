from __future__ import annotations

import os
import subprocess
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import shapiro, skew

from sklearn.datasets import fetch_california_housing
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

from formatting import format_inr, usd100k_to_inr


def open_path(path: str) -> None:
    """
    Open a file/folder in the default OS app without blocking the pipeline.
    Falls back silently if the platform doesn't support it.
    """
    try:
        if sys.platform.startswith("win"):
            # Some IDE/terminal setups block os.startfile / explorer spawning.
            # `cmd /c start` is the most reliable "open" mechanism on Windows.
            try:
                os.startfile(path)  # type: ignore[attr-defined]
            except Exception:
                subprocess.Popen(
                    ["cmd", "/c", "start", "", path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            return
        if sys.platform == "darwin":
            subprocess.Popen(["open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        subprocess.Popen(["xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        # Non-fatal: plot is still saved to disk.
        return


def set_plot_style() -> None:
    sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
        }
    )


def load_data() -> pd.DataFrame:
    raw = fetch_california_housing(as_frame=True)
    df = raw.frame.copy()
    df.columns = [
        "MedInc",
        "HouseAge",
        "AveRooms",
        "AveBedrms",
        "Population",
        "AveOccup",
        "Latitude",
        "Longitude",
        "MedHouseVal",
    ]
    return df


def print_quick_summary(df: pd.DataFrame, *, usd_to_inr: float = 83.0, compact_inr: bool = True) -> None:
    print("=" * 60)
    print("HOUSE PRICE PREDICTION (California Housing -> INR display)")
    print("=" * 60)
    print(f"Rows x Cols: {df.shape[0]:,} x {df.shape[1]}")
    target_median_inr = usd100k_to_inr(df["MedHouseVal"].median(), usd_to_inr)
    print(f"Target median approx: {format_inr(target_median_inr, compact=compact_inr)}")
    print()

    desc = df.describe().T
    desc["skew"] = df.skew(numeric_only=True)
    desc["missing"] = df.isnull().sum()
    pd.set_option("display.float_format", "{:.3f}".format)
    print(desc[["mean", "std", "min", "50%", "max", "skew", "missing"]])
    print()

    p = shapiro(df["MedHouseVal"].sample(500, random_state=42)).pvalue
    print(f"Shapiro-Wilk (sample=500) p-value: {p:.3e}")
    print()


def plot_target_distribution(df: pd.DataFrame, out_path: str, *, show: bool = False) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Target Distribution (MedHouseVal)", y=1.02)

    axes[0].hist(df["MedHouseVal"], bins=50, edgecolor="white", alpha=0.85)
    axes[0].set_title("Histogram")
    axes[0].set_xlabel("MedHouseVal (USD $100k units)")
    axes[0].set_ylabel("Count")

    sns.boxplot(y=df["MedHouseVal"], ax=axes[1])
    axes[1].set_title("Boxplot")
    axes[1].set_ylabel("MedHouseVal (USD $100k units)")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    if show:
        plt.show(block=True)
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, out_path: str, *, show: bool = False) -> None:
    corr = df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    if show:
        plt.show(block=True)
    plt.close(fig)


def remove_target_outliers_iqr(df: pd.DataFrame, target: str) -> pd.DataFrame:
    q1, q3 = df[target].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return df[(df[target] >= lower) & (df[target] <= upper)].copy()


def clip_features(df: pd.DataFrame, caps: Dict[str, float]) -> pd.DataFrame:
    out = df.copy()
    for col, cap in caps.items():
        if col in out.columns:
            out[col] = out[col].clip(upper=cap)
    return out


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["RoomsPerPerson"] = out["AveRooms"] / out["AveOccup"]
    out["BedsToRoomsRatio"] = out["AveBedrms"] / out["AveRooms"]
    out["PopDensity"] = out["Population"] / out["AveOccup"]
    out["IncomePerRoom"] = out["MedInc"] / out["AveRooms"]
    out["CoastalProximity"] = np.abs(out["Longitude"] + 119.5)
    return out


def log_transform_skewed_features(
    df: pd.DataFrame, target: str, skew_threshold: float = 1.0
) -> Tuple[pd.DataFrame, List[str]]:
    out = df.copy()
    transformed: List[str] = []
    for col in out.columns:
        if col == target:
            continue
        if out[col].dtype.kind in {"i", "u", "f"} and abs(skew(out[col])) > skew_threshold:
            out[col] = np.log1p(out[col])
            transformed.append(col)
    return out, transformed


def prepare_xy(df: pd.DataFrame, target: str) -> Tuple[pd.DataFrame, pd.Series]:
    x = df.drop(columns=[target])
    y = np.log1p(df[target])
    return x, y


def evaluate_regression(
    name: str,
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
    *,
    usd_to_inr: float = 83.0,
    compact_inr: bool = True,
) -> Dict[str, float]:
    y_true = np.expm1(y_true_log)
    y_pred = np.expm1(y_pred_log)

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / (y_true + 1e-9))) * 100)

    print(name)
    rmse_inr = rmse * 100_000 * usd_to_inr
    mae_inr = mae * 100_000 * usd_to_inr
    print(f"  RMSE: {format_inr(rmse_inr, compact=compact_inr)}")
    print(f"  MAE : {format_inr(mae_inr, compact=compact_inr)}")
    print(f"  MAPE: {mape:.2f}%")
    print(f"  R2  : {r2:.4f}")
    print()

    return {"name": name, "RMSE": rmse, "MAE": mae, "MAPE": mape, "R2": r2}


def train_ridge_baseline(x_train: pd.DataFrame, y_train: pd.Series, x_test: pd.DataFrame) -> np.ndarray:
    scaler = StandardScaler()
    x_train_sc = scaler.fit_transform(x_train)
    x_test_sc = scaler.transform(x_test)
    model = Ridge(alpha=10.0)
    model.fit(x_train_sc, y_train)
    return model.predict(x_test_sc)


def train_xgboost(x_train: pd.DataFrame, y_train: pd.Series, x_valid: pd.DataFrame, y_valid: pd.Series, params: Dict):
    if not XGBOOST_AVAILABLE:
        raise ImportError("xgboost is not installed. Install it with: pip install xgboost")
    model = xgb.XGBRegressor(**params, early_stopping_rounds=30)
    model.fit(x_train, y_train, eval_set=[(x_valid, y_valid)], verbose=False)
    return model, model.predict(x_valid)


def plot_feature_importance_xgb(model, feature_names: List[str], out_path: str, *, show: bool = False) -> None:
    importances = pd.Series(model.feature_importances_, index=feature_names).sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    importances.plot(kind="barh", ax=ax)
    ax.set_title("XGBoost Feature Importance")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    if show:
        plt.show(block=True)
    plt.close(fig)


def plot_permutation_importance(model, x_test, y_test, feature_names: List[str], out_path: str, *, show: bool = False) -> None:
    perm = permutation_importance(model, x_test, y_test, n_repeats=10, random_state=42)
    pi = pd.Series(perm.importances_mean, index=feature_names).sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    pi.plot(kind="barh", ax=ax)
    ax.set_title("Permutation Importance (Test Set)")
    ax.set_xlabel("Mean importance (R2 drop)")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    if show:
        plt.show(block=True)
    plt.close(fig)


def run_pipeline(cfg) -> None:
    set_plot_style()

    df = load_data()
    print_quick_summary(df, usd_to_inr=cfg.currency.usd_to_inr, compact_inr=cfg.currency.use_compact_units)

    if cfg.make_plots:
        show = bool(getattr(cfg, "show_plots_one_by_one", False))
        plot_target_distribution(df, "01_target_distribution.png", show=show)
        plot_correlation_heatmap(df, "02_correlation_heatmap.png", show=show)

    df_prep = df.copy()
    if cfg.remove_target_outliers_iqr:
        before = len(df_prep)
        df_prep = remove_target_outliers_iqr(df_prep, target="MedHouseVal")
        print(f"Outliers removed (IQR on target): {before - len(df_prep):,}\n")

    df_prep = clip_features(df_prep, cfg.clip_caps)
    df_prep = add_engineered_features(df_prep)
    df_prep, transformed = log_transform_skewed_features(df_prep, target="MedHouseVal")
    if transformed:
        print(f"Log-transformed skewed features (|skew|>1): {transformed}\n")

    x, y = prepare_xy(df_prep, target="MedHouseVal")
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=cfg.test_size, random_state=cfg.random_state
    )
    print(f"Train size: {len(x_train):,} | Test size: {len(x_test):,}\n")

    ridge_preds = train_ridge_baseline(x_train, y_train, x_test)
    ridge_metrics = evaluate_regression(
        "Ridge Regression (Baseline)",
        y_test.values,
        ridge_preds,
        usd_to_inr=cfg.currency.usd_to_inr,
        compact_inr=cfg.currency.use_compact_units,
    )

    xgb_model, xgb_preds = train_xgboost(x_train, y_train, x_test, y_test, cfg.xgb_params)
    xgb_metrics = evaluate_regression(
        "XGBoost Regressor",
        y_test.values,
        xgb_preds,
        usd_to_inr=cfg.currency.usd_to_inr,
        compact_inr=cfg.currency.use_compact_units,
    )

    summary = pd.DataFrame([ridge_metrics, xgb_metrics]).set_index("name")
    summary["RMSE_INR"] = (summary["RMSE"] * 100_000 * cfg.currency.usd_to_inr).map(
        lambda v: format_inr(v, compact=cfg.currency.use_compact_units)
    )
    summary["MAE_INR"] = (summary["MAE"] * 100_000 * cfg.currency.usd_to_inr).map(
        lambda v: format_inr(v, compact=cfg.currency.use_compact_units)
    )
    summary["MAPE%"] = summary["MAPE"].map("{:.2f}%".format)
    summary["R2"] = summary["R2"].map("{:.4f}".format)

    print("=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    print(summary[["RMSE_INR", "MAE_INR", "MAPE%", "R2"]].to_string())
    print()

    if cfg.make_plots:
        feature_names = list(x.columns)
        show = bool(getattr(cfg, "show_plots_one_by_one", False))
        plot_feature_importance_xgb(xgb_model, feature_names, "03_xgb_feature_importance.png", show=show)
        plot_permutation_importance(xgb_model, x_test, y_test, feature_names, "04_permutation_importance.png", show=show)

        # If not showing interactively, open the output folder once
        if (not show) and getattr(cfg, "open_plots", False):
            out_dir = os.path.abspath(".")
            print(f"\nPlots saved in: {out_dir}")
            print(f"Open folder manually (PowerShell): explorer.exe \"{out_dir}\"")
            open_path(out_dir)

