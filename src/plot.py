"""
Visualization functions for forecast results.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import Dict, List
import os


def plot_predictions_vs_actual(
    results: Dict[str, Dict],
    save_path: str = "reports/pred_vs_actual.png",
    models_to_plot: List[str] = None,
    figsize: tuple = (14, 6)
):
    """
    Plot predicted vs actual values for selected models.

    Parameters
    ----------
    results : Dict[str, Dict]
        Results from backtest: {model_name: {predictions, actuals, dates}}
    save_path : str
        Path to save the plot
    models_to_plot : List[str], optional
        List of model names to plot (default: all models)
    figsize : tuple
        Figure size
    """
    if models_to_plot is None:
        models_to_plot = list(results.keys())

    fig, ax = plt.subplots(figsize=figsize)

    # Plot actual values (same for all models)
    first_model = list(results.keys())[0]
    dates = results[first_model]['dates']
    actuals = results[first_model]['actuals']

    ax.plot(dates, actuals, 'k-', linewidth=2, label='Actual', alpha=0.7)

    # Plot predictions for each model
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    for i, model_name in enumerate(models_to_plot):
        if model_name not in results:
            continue

        result = results[model_name]
        color = colors[i % len(colors)]

        ax.plot(
            result['dates'],
            result['predictions'],
            color=color,
            linestyle='--',
            linewidth=1.5,
            label=model_name,
            alpha=0.8
        )

    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('YoY Inflation (%)', fontsize=12)
    ax.set_title('1-Month Ahead Forecasts vs Actual', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_forecast_errors(
    results: Dict[str, Dict],
    save_path: str = "reports/error_over_time.png",
    models_to_plot: List[str] = None,
    figsize: tuple = (14, 8)
):
    """
    Plot forecast errors over time for selected models.

    Parameters
    ----------
    results : Dict[str, Dict]
        Results from backtest
    save_path : str
        Path to save the plot
    models_to_plot : List[str], optional
        List of model names to plot
    figsize : tuple
        Figure size
    """
    if models_to_plot is None:
        models_to_plot = list(results.keys())

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    for i, model_name in enumerate(models_to_plot):
        if model_name not in results:
            continue

        result = results[model_name]
        errors = result['predictions'] - result['actuals']
        abs_errors = np.abs(errors)
        color = colors[i % len(colors)]

        # Forecast errors
        ax1.plot(
            result['dates'],
            errors,
            color=color,
            linewidth=1.5,
            label=model_name,
            alpha=0.7
        )

        # Absolute errors
        ax2.plot(
            result['dates'],
            abs_errors,
            color=color,
            linewidth=1.5,
            label=model_name,
            alpha=0.7
        )

    ax1.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    ax1.set_ylabel('Forecast Error', fontsize=12)
    ax1.set_title('Forecast Errors Over Time', fontsize=14, fontweight='bold')
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel('Date', fontsize=12)
    ax2.set_ylabel('Absolute Error', fontsize=12)
    ax2.set_title('Absolute Forecast Errors Over Time', fontsize=14, fontweight='bold')
    ax2.legend(loc='best', fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_results_summary(
    results_df: pd.DataFrame,
    save_path: str = "reports/model_comparison.png",
    figsize: tuple = (10, 6)
):
    """
    Plot bar chart comparing model performance.

    Parameters
    ----------
    results_df : pd.DataFrame
        Results dataframe with columns: model, MAE, RMSE
    save_path : str
        Path to save the plot
    figsize : tuple
        Figure size
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    x = range(len(results_df))
    models = results_df['model'].tolist()

    # MAE
    ax1.bar(x, results_df['MAE'], color='steelblue', alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=45, ha='right')
    ax1.set_ylabel('MAE', fontsize=12)
    ax1.set_title('Mean Absolute Error', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')

    # RMSE
    ax2.bar(x, results_df['RMSE'], color='coral', alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=45, ha='right')
    ax2.set_ylabel('RMSE', fontsize=12)
    ax2.set_title('Root Mean Squared Error', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


if __name__ == "__main__":
    # Quick test with dummy data
    dates = pd.date_range('2006-01-01', periods=100, freq='M')
    actuals = np.sin(np.arange(100) * 0.1) + 2.0

    dummy_results = {
        'Model A': {
            'dates': dates,
            'actuals': actuals,
            'predictions': actuals + np.random.randn(100) * 0.1
        },
        'Model B': {
            'dates': dates,
            'actuals': actuals,
            'predictions': actuals + np.random.randn(100) * 0.15
        }
    }

    plot_predictions_vs_actual(dummy_results, save_path='test_pred.png')
    plot_forecast_errors(dummy_results, save_path='test_errors.png')
    print("Test plots created")
