#!/usr/bin/env python3
"""
Main pipeline for macroeconomic forecasting project.

Runs the complete workflow:
1. Load data from FRED
2. Run walk-forward backtest
3. Evaluate models
4. Generate plots and reports
"""
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from data import load_and_prepare_data
from models import get_all_models
from backtest import WalkForwardBacktest
from metrics import create_results_dataframe
from plot import (
    plot_predictions_vs_actual,
    plot_forecast_errors,
    plot_results_summary
)


def main():
    """Run the complete forecasting pipeline."""
    print("=" * 70)
    print("MACROECONOMIC FORECASTING: BASELINE → ML UPGRADE")
    print("=" * 70)

    # 1. Load data
    print("\n[1/5] Loading data from FRED...")
    try:
        cpi, df = load_and_prepare_data(
            series_id="CPIAUCSL",
            start_date="1990-01-01"
        )
        print(f"  ✓ Loaded {len(df)} monthly observations")
        print(f"  ✓ Date range: {df.index[0].strftime('%Y-%m')} to {df.index[-1].strftime('%Y-%m')}")
        print(f"  ✓ Target: YoY Inflation Rate")
    except Exception as e:
        print(f"  ✗ Error loading data: {e}")
        return 1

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
        output_path = "reports/results.csv"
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
        top_models = results_df['model'].tolist()[:4]  # Top 4 by RMSE

        plot_predictions_vs_actual(
            results,
            save_path="reports/pred_vs_actual.png",
            models_to_plot=top_models
        )

        plot_forecast_errors(
            results,
            save_path="reports/error_over_time.png",
            models_to_plot=top_models
        )

        plot_results_summary(
            results_df,
            save_path="reports/model_comparison.png"
        )

        print("  ✓ All plots generated")

    except Exception as e:
        print(f"  ✗ Error generating plots: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # Summary
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print("\nOutputs:")
    print("  • reports/results.csv - Model performance metrics")
    print("  • reports/pred_vs_actual.png - Forecast vs actual plot")
    print("  • reports/error_over_time.png - Error analysis plot")
    print("  • reports/model_comparison.png - Model comparison chart")
    print("\nBest model (by RMSE):", results_df.iloc[0]['model'])
    print(f"  MAE: {results_df.iloc[0]['MAE']:.4f}")
    print(f"  RMSE: {results_df.iloc[0]['RMSE']:.4f}")
    print("\nNext steps:")
    print("  • Review reports/report.md for detailed analysis")
    print("  • Experiment with additional features or models")
    print("  • Try multi-step ahead forecasting")
    print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
