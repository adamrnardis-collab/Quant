"""
Model implementations for time series forecasting.

Includes econometric baselines and ML models.
"""
import numpy as np
import pandas as pd
from typing import Optional, Union
from abc import ABC, abstractmethod

from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from statsmodels.tsa.ar_model import AutoReg


class ForecastModel(ABC):
    """Base class for forecast models."""

    def __init__(self, name: str):
        self.name = name
        self.model = None

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Fit the model."""
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        pass


class SeasonalNaiveModel(ForecastModel):
    """
    Seasonal naive forecast: yhat_{t+1} = y_t

    For 1-step ahead, this just uses the most recent value.
    """

    def __init__(self):
        super().__init__("Seasonal Naive")
        self.last_value = None

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Store the last value from training data."""
        self.last_value = y.iloc[-1]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict using the last known value."""
        n_predictions = len(X)
        return np.full(n_predictions, self.last_value)


class ARModel(ForecastModel):
    """
    Autoregressive model using statsmodels.

    Fits an AR(p) model on the target series.
    """

    def __init__(self, lags: int = 12, seasonal: bool = True):
        super().__init__(f"AR({lags})")
        self.lags = lags
        self.seasonal = seasonal
        self.model = None
        self._train_data = None

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Fit AR model."""
        # Store training data for prediction
        self._train_data = y.copy()

        # Fit AR model
        try:
            self.model = AutoReg(
                y,
                lags=self.lags,
                seasonal=self.seasonal,
                old_names=False
            ).fit()
        except Exception as e:
            # Fallback to simpler model if fitting fails
            print(f"Warning: AR model fitting failed, using lag=1: {e}")
            self.model = AutoReg(y, lags=1, old_names=False).fit()

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make 1-step ahead predictions."""
        predictions = []

        # For each prediction point, forecast 1-step ahead
        for i in range(len(X)):
            try:
                # Forecast 1 step ahead from the current model
                forecast = self.model.forecast(steps=1)
                predictions.append(forecast.iloc[0] if hasattr(forecast, 'iloc') else forecast[0])
            except Exception:
                # Fallback to last value if forecast fails
                predictions.append(self._train_data.iloc[-1])

        return np.array(predictions)


class RidgeModel(ForecastModel):
    """
    Ridge regression with proper scaling pipeline.

    Prevents leakage by fitting scaler only on training data.
    """

    def __init__(self, alpha: float = 1.0, random_state: int = 42):
        super().__init__("Ridge")
        self.alpha = alpha
        self.random_state = random_state

        # Create pipeline: scale then regress
        self.model = Pipeline([
            ('scaler', StandardScaler()),
            ('ridge', Ridge(alpha=alpha, random_state=random_state))
        ])

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Fit Ridge model with scaling."""
        self.model.fit(X, y)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X)


class GradientBoostingModel(ForecastModel):
    """
    Gradient Boosting Regressor.

    No scaling needed for tree-based models.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        random_state: int = 42
    ):
        super().__init__("Gradient Boosting")
        self.model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=random_state
        )

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Fit Gradient Boosting model."""
        self.model.fit(X, y)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X)


def get_all_models() -> list:
    """
    Get list of all models to compare.

    Returns
    -------
    list
        List of model instances
    """
    return [
        SeasonalNaiveModel(),
        ARModel(lags=12),
        RidgeModel(alpha=1.0),
        GradientBoostingModel(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3
        )
    ]


if __name__ == "__main__":
    # Quick test
    from data import load_and_prepare_data
    from features import create_lag_features, split_features_target

    _, inflation_df = load_and_prepare_data()
    df_features = create_lag_features(inflation_df)
    X, y = split_features_target(df_features)

    # Test train/test split
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    # Test each model
    for model in get_all_models():
        print(f"\nTesting {model.name}...")
        model.fit(X_train, y_train)
        predictions = model.predict(X_test[:5])
        print(f"First 5 predictions: {predictions}")
