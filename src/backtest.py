"""
Walk-forward backtesting for time series models.

Implements expanding window evaluation with proper leakage prevention.
"""
import pandas as pd
import numpy as np
from typing import Dict, List
from datetime import datetime

from models import ForecastModel
from features import create_lag_features, split_features_target


class WalkForwardBacktest:
    """
    Walk-forward backtesting with expanding window.

    Protocol:
    - Start with initial training period up to initial_train_end
    - For each time step t from that point forward:
      1. Train on all data up to time t (inclusive)
      2. Predict y_{t+1}
      3. Move to next time step
    - All feature engineering happens within each train window
    """

    def __init__(
        self,
        initial_train_end: str = "2005-12-01",
        horizon: int = 1
    ):
        """
        Initialize backtester.

        Parameters
        ----------
        initial_train_end : str
            End date of initial training period (YYYY-MM-DD)
        horizon : int
            Forecast horizon (default: 1 for 1-step ahead)
        """
        self.initial_train_end = pd.to_datetime(initial_train_end)
        self.horizon = horizon

    def run_backtest(
        self,
        model: ForecastModel,
        df: pd.DataFrame,
        verbose: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        Run walk-forward backtest for a single model.

        Parameters
        ----------
        model : ForecastModel
            Model to evaluate
        df : pd.DataFrame
            Full dataset with target column
        verbose : bool
            Print progress

        Returns
        -------
        Dict[str, np.ndarray]
            Dictionary with 'predictions', 'actuals', 'dates'
        """
        predictions = []
        actuals = []
        dates = []

        # Find initial train end index
        train_dates = df.index[df.index <= self.initial_train_end]
        if len(train_dates) == 0:
            raise ValueError(
                f"No data before initial_train_end {self.initial_train_end}"
            )

        initial_idx = len(train_dates) - 1

        # Walk forward from initial_idx+1 to end-1
        # (we need at least one more point to predict)
        total_steps = len(df) - initial_idx - self.horizon

        if verbose:
            print(f"\n{model.name}:")
            print(f"  Initial train period: {df.index[0]} to {df.index[initial_idx]}")
            print(f"  Backtest steps: {total_steps}")

        for i in range(total_steps):
            current_train_end_idx = initial_idx + i
            predict_idx = current_train_end_idx + self.horizon

            if predict_idx >= len(df):
                break

            # Get training data up to current time
            df_train = df.iloc[:current_train_end_idx + 1]

            # Create features using only training data
            df_train_features = create_lag_features(df_train)

            if len(df_train_features) < 20:
                # Skip if too little training data after lagging
                continue

            X_train, y_train = split_features_target(df_train_features)

            # Fit model on training data
            try:
                model.fit(X_train, y_train)
            except Exception as e:
                if verbose:
                    print(f"  Warning: Model fitting failed at step {i}: {e}")
                continue

            # Prepare test point
            # Get data up to and including predict_idx to create features
            df_test = df.iloc[:predict_idx + 1]
            df_test_features = create_lag_features(df_test)

            # Get the last row (which is the prediction point)
            if len(df_test_features) == 0:
                continue

            X_test = df_test_features.drop(columns=['target']).iloc[[-1]]
            y_test = df_test_features['target'].iloc[-1]

            # Make prediction
            try:
                y_pred = model.predict(X_test)[0]
            except Exception as e:
                if verbose:
                    print(f"  Warning: Prediction failed at step {i}: {e}")
                continue

            # Store results
            predictions.append(y_pred)
            actuals.append(y_test)
            dates.append(df.index[predict_idx])

        if verbose:
            print(f"  Completed: {len(predictions)} predictions")

        return {
            'predictions': np.array(predictions),
            'actuals': np.array(actuals),
            'dates': pd.DatetimeIndex(dates)
        }

    def run_multiple_models(
        self,
        models: List[ForecastModel],
        df: pd.DataFrame,
        verbose: bool = True
    ) -> Dict[str, Dict]:
        """
        Run backtest for multiple models.

        Parameters
        ----------
        models : List[ForecastModel]
            List of models to evaluate
        df : pd.DataFrame
            Full dataset
        verbose : bool
            Print progress

        Returns
        -------
        Dict[str, Dict]
            Results for each model: {model_name: results_dict}
        """
        results = {}

        for model in models:
            try:
                results[model.name] = self.run_backtest(model, df, verbose)
            except Exception as e:
                print(f"Error running backtest for {model.name}: {e}")
                continue

        return results


if __name__ == "__main__":
    # Quick test
    from data import load_and_prepare_data
    from models import get_all_models

    _, df = load_and_prepare_data()
    print(f"Data loaded: {len(df)} observations")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")

    backtester = WalkForwardBacktest(initial_train_end="2005-12-01")
    models = get_all_models()

    results = backtester.run_multiple_models(models, df, verbose=True)

    for model_name, result in results.items():
        n_preds = len(result['predictions'])
        print(f"\n{model_name}: {n_preds} predictions")
        if n_preds > 0:
            print(f"  First prediction: {result['predictions'][0]:.2f}")
            print(f"  First actual: {result['actuals'][0]:.2f}")
