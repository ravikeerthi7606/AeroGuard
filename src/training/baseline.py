
from xgboost import XGBRegressor


def build_xgboost_baseline(
    random_state: int = 42,
) -> XGBRegressor:
    """
    Build the initial AeroGuard XGBoost RUL regression baseline.

    These are fixed baseline parameters, not tuned hyperparameters.
    """

    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1,
        reg_lambda=1.0,
        random_state=random_state,
        tree_method="hist",
        n_jobs=-1,
        eval_metric="rmse",
    )
