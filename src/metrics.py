"""
Evaluation metrics for forecast models.
"""
import numpy as np
import pandas as pd
from typing import Dict


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Mean Absolute Error."""
    return np.mean(np.abs(y_true - y_pred))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Root Mean Squared Error."""
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def mean_absolute_percentage_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    epsilon: float = 1e-10
) -> float:
    """
    Calculate Mean Absolute Percentage Error.

    Adds small epsilon to avoid division by zero.
    """
    return np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute multiple evaluation metrics.

    Parameters
    ----------
    y_true : np.ndarray
        Actual values
    y_pred : np.ndarray
        Predicted values

    Returns
    -------
    Dict[str, float]
        Dictionary of metric names and values
    """
    return {
        'MAE': mean_absolute_error(y_true, y_pred),
        'RMSE': root_mean_squared_error(y_true, y_pred),
        'MAPE': mean_absolute_percentage_error(y_true, y_pred),
        'n_forecasts': len(y_true)
    }


def create_results_dataframe(results: Dict[str, Dict]) -> pd.DataFrame:
    """
    Create a summary dataframe from backtest results.

    Parameters
    ----------
    results : Dict[str, Dict]
        Results from backtest: {model_name: {predictions, actuals, dates}}

    Returns
    -------
    pd.DataFrame
        Summary dataframe with metrics for each model
    """
    rows = []

    for model_name, result in results.items():
        metrics = evaluate_predictions(
            result['actuals'],
            result['predictions']
        )
        rows.append({
            'model': model_name,
            **metrics
        })

    df = pd.DataFrame(rows)

    # Sort by RMSE (best first)
    df = df.sort_values('RMSE')

    return df


if __name__ == "__main__":
    # Quick test
    y_true = np.array([1.5, 2.0, 2.5, 3.0])
    y_pred = np.array([1.6, 1.9, 2.6, 2.9])

    metrics = evaluate_predictions(y_true, y_pred)
    print("Test metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")
