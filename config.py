from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from formatting import CurrencyConfig


@dataclass(frozen=True)
class Config:
    random_state: int = 42
    test_size: float = 0.2

    make_plots: bool = True
    open_plots: bool = True
    show_plots_one_by_one: bool = False
    compute_shap: bool = False
    shap_sample_size: int = 500

    remove_target_outliers_iqr: bool = True
    clip_caps: Dict[str, float] = None
    xgb_params: Dict = None
    currency: CurrencyConfig = CurrencyConfig()


def get_config() -> Config:
    return Config(
        clip_caps={"AveRooms": 15, "AveBedrms": 5, "AveOccup": 10, "Population": 10000},
        xgb_params={
            "n_estimators": 600,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": 42,
            "n_jobs": -1,
            "verbosity": 0,
            "eval_metric": "rmse",
        },
        currency=CurrencyConfig(usd_to_inr=83.0, use_compact_units=True),
        # If you want each seaborn/matplotlib plot to open in its own window
        # (close one window -> the next plot shows), set this to True:
        show_plots_one_by_one=True,
        # When showing plots one-by-one, opening the folder is unnecessary.
        open_plots=False,
    )

