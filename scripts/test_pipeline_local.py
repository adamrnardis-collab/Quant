#!/usr/bin/env python3
"""
Test pipeline with synthetic data (for environments without internet access).
"""
import sys
import os
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from features import create_lag_features, split_features_target
from models import get_all_models
from backtest import WalkForwardBacktest
from metrics import create_results_dataframe
from plot import plot_predictions_vs_actual, plot_forecast_errors, plot_results_summary


def create_synthetic_inflation_data(n_periods=300, start_date="1990-01-01"):
    """Create synthetic inflation data for testing."""
    dates = pd.date_range(start=start_date, periods=n_periods, freq='MS')

    # Create realistic-looking inflation data
    np.random.seed(42)

    # Base trend
    trend = 2.5 + 0.5 * np.sin(np.arange(n_periods) * 2 * np.pi / 120)

    # Seasonal component
    seasonal = 0.3 * np.sin(np.arange(n_periods) * 2 * np.pi / 12)

    # Random noise
    noise = np.random.randn(n_periods) * 0.5

    # Combine
    inflation = trend + seasonal + noise

    # Add some regime changes
    inflation[200:220] += 1.5  # High inflation period
    inflation[220:250] -= 1.0  # Cooling period

    df = pd.DataFrame({
        'target': inflation
    }, index=dates)

    return df


def main():
    """Run the complete forecasting pipeline with synthetic data."""
    print("=" * 70)
    print("MACROECONOMIC FORECASTING: PIPELINE TEST (SYNTHETIC DATA)")
    print("=" * 70)

    # 1. Create synthetic data
    print("\n[1/5] Creating synthetic inflation data...")
    df = create_synthetic_inflation_data(n_periods=300, start_date="1990-01-01")
    print(f"  ✓ Created {len(df)} monthly observations")
    print(f"  ✓ Date range: {df.index[0].strftime('%Y-%m')} to {df.index[-1].strftime('%Y-%m')}")
    print(f"  ✓ Mean inflation: {df['target'].mean():.2f}%")
    print(f"  ✓ Std deviation: {df['target'].std():.2f}%")

    # 2. Initialize models
    print("\n[2/5] Initializing models...")
    models = get_all_models()
    for model in models:
        print(f"  • {model.name}")

    # 3. Run backtest
    print("\n[3/5] Running walk-forward backtest...")
    print("  Method: Expanding window, 1-month ahead forecast")
    print("  Initial training period ends: 2005-12")

    backtester = WalkForwardBacktest(initial_train_end="2005-12-01")

    try:
        results = backtester.run_multiple_models(models, df, verbose=True)

        if not results:
            print("  ✗ No results generated")
            return 1

        print(f"\n  ✓ Backtest completed for {len(results)} models")

    except Exception as e:
        print(f"  ✗ Error during backtest: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # 4. Evaluate and save results
    print("\n[4/5] Evaluating model performance...")
    try:
        results_df = create_results_dataframe(results)
        print("\nResults:")
        print(results_df.to_string(index=False))

        # Save results
        output_path = "reports/results_test.csv"
        os.makedirs("reports", exist_ok=True)
        results_df.to_csv(output_path, index=False)
        print(f"\n  ✓ Results saved to {output_path}")

    except Exception as e:
        print(f"  ✗ Error evaluating results: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # 5. Generate plots
    print("\n[5/5] Generating visualizations...")
    try:
        # Select top models for plotting
        top_models = results_df['model'].tolist()[:4]

        plot_predictions_vs_actual(
            results,
            save_path="reports/pred_vs_actual_test.png",
            models_to_plot=top_models
        )

        plot_forecast_errors(
            results,
            save_path="reports/error_over_time_test.png",
            models_to_plot=top_models
        )

        plot_results_summary(
            results_df,
            save_path="reports/model_comparison_test.png"
        )

        print("  ✓ All plots generated")

    except Exception as e:
        print(f"  ✗ Error generating plots: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # Summary
    print("\n" + "=" * 70)
    print("PIPELINE TEST COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print("\nOutputs:")
    print("  • reports/results_test.csv")
    print("  • reports/pred_vs_actual_test.png")
    print("  • reports/error_over_time_test.png")
    print("  • reports/model_comparison_test.png")
    print("\nBest model (by RMSE):", results_df.iloc[0]['model'])
    print(f"  MAE: {results_df.iloc[0]['MAE']:.4f}")
    print(f"  RMSE: {results_df.iloc[0]['RMSE']:.4f}")
    print("\n✓ All pipeline components working correctly!")
    print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
