"""需要予測モデルDemandModel。時刻の特徴量は、time_colで指定した時刻の列からモデルの中で計算する。"""
import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb

DEMAND_FEATURES = ["pickups_1h", "pickups_avg_24h", "pickups_avg_168h", "pickups_same_hour_1w"]
TIME_FEATURES = ["hour_of_day", "day_of_week", "is_weekend"]
DEFAULT_TIME_COL = "pickup_hour"
DEFAULT_XGB_PARAMS = {
    "objective": "reg:squarederror",
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 8,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "random_state": 42,
}


def add_time_features(df: pd.DataFrame, time_col: str = DEFAULT_TIME_COL) -> pd.DataFrame:
    ts = pd.to_datetime(df[time_col])
    return df.assign(
        hour_of_day=ts.dt.hour,
        day_of_week=ts.dt.dayofweek,  # 月曜日が0
        is_weekend=(ts.dt.dayofweek >= 5).astype("int64"),
    )


class DemandModel(mlflow.pyfunc.PythonModel):
    def __init__(
        self, xgb_params: dict | None = None, booster: xgb.Booster | None = None, time_col: str = DEFAULT_TIME_COL
    ):
        self.xgb_params = {**DEFAULT_XGB_PARAMS, **(xgb_params or {})}
        self.regressor = None
        # 2日目以降: xgboost.trainで学習したBoosterを受け取る
        self.booster = booster
        # 12日目: 時刻の特徴量を計算する列の名前
        self.time_col = time_col

    def _matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        # 11日目までに記録したインスタンスにはtime_colがないので、既定値を使う
        time_col = getattr(self, "time_col", DEFAULT_TIME_COL)
        return add_time_features(df, time_col)[DEMAND_FEATURES + TIME_FEATURES].astype("float64")

    def fit(self, df: pd.DataFrame, label_col: str = "label") -> "DemandModel":
        self.regressor = xgb.XGBRegressor(**self.xgb_params)
        self.regressor.fit(self._matrix(df), df[label_col].astype("float64"))
        return self

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:
        # 乗車数は負にならないので、0未満の予測は0にする
        x = self._matrix(model_input)
        raw = self.booster.predict(xgb.DMatrix(x)) if self.booster is not None else self.regressor.predict(x)
        return np.clip(raw, 0, None)
