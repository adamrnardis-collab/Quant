# Economic Forecasting: Baseline → ML Upgrade

A complete, production-ready machine learning project demonstrating how ML models can improve upon traditional econometric forecasting baselines for macroeconomic time series.

## 🎯 Problem Statement

**Objective**: Forecast US inflation (YoY CPI) 1-month ahead using both traditional econometric baselines and modern machine learning models, comparing their performance with proper time-series validation.

**Why it matters**: Accurate inflation forecasting is critical for:
- Central bank monetary policy decisions
- Investment portfolio management
- Business planning and pricing strategies

## 📊 Data

**Source**: Federal Reserve Economic Data (FRED)
**Series**: CPIAUCSL (Consumer Price Index for All Urban Consumers)
**Time Period**: 1990-01-01 to present (latest available)
**Transformation**: Year-over-year (YoY) inflation rate

```
YoY Inflation (%) = 100 × (log(CPI_t) - log(CPI_{t-12}))
```

## 🔬 Methodology

### Models Compared

**Econometric Baselines:**
1. **Seasonal Naive**: Uses the most recent observed value
2. **AR(12)**: Autoregressive model with 12 lags

**Machine Learning Models:**
3. **Ridge Regression**: Regularized linear regression on lag features
4. **Gradient Boosting**: Ensemble tree-based model

### Features

All ML models use consistent features:
- **Lag features**: Previous 1, 2, 3, 6, and 12 months of inflation
- **Seasonal indicators**: Month-of-year one-hot encoding (12 dummies)

### Backtesting Protocol

**Walk-forward validation with expanding window** to prevent data leakage:

1. Initial training period: All data up to 2005-12-01
2. For each month t from 2006-01 onwards:
   - Train model on all data up to month t (inclusive)
   - Predict inflation for month t+1
   - Record actual value when available
   - Expand training window and repeat

**Key leakage prevention measures:**
- Features created only from past observations (proper lag alignment)
- Scalers fit only on training data (using sklearn Pipelines)
- No future information used in feature engineering
- Models retrained at each step (or predictions made from current model state)

### Evaluation Metrics

- **MAE** (Mean Absolute Error): Average prediction error magnitude
- **RMSE** (Root Mean Squared Error): Penalizes larger errors more heavily
- **MAPE** (Mean Absolute Percentage Error): Scale-independent error measure

## 🚀 Quick Start

### Prerequisites

- Python 3.10 or higher
- pip package manager

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd Quant

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Linux/Mac:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Pipeline

```bash
# Run the complete forecasting pipeline
python scripts/run_pipeline.py
```

The script will:
1. Download latest CPI data from FRED
2. Transform to YoY inflation
3. Run walk-forward backtest for all models
4. Evaluate performance metrics
5. Generate visualizations

**Runtime**: ~30-60 seconds depending on your machine and internet connection.

## 📁 Project Structure

```
Quant/
├── README.md                   # This file
├── requirements.txt            # Python dependencies
├── .gitignore                  # Git ignore rules
│
├── src/                        # Source code modules
│   ├── data.py                 # FRED data fetching and transformation
│   ├── features.py             # Lag feature engineering
│   ├── models.py               # Model implementations
│   ├── backtest.py             # Walk-forward backtesting logic
│   ├── metrics.py              # Evaluation metrics
│   └── plot.py                 # Visualization functions
│
├── scripts/                    # Executable scripts
│   └── run_pipeline.py         # Main pipeline orchestrator
│
├── reports/                    # Generated outputs
│   ├── results.csv             # Model performance comparison
│   ├── pred_vs_actual.png      # Forecast vs actual plot
│   ├── error_over_time.png     # Error analysis over time
│   ├── model_comparison.png    # Model comparison bar chart
│   └── report.md               # Detailed analysis report
│
└── notebooks/                  # Jupyter notebooks (optional)
```

## 📈 Expected Outputs

After running the pipeline, check the `reports/` directory:

### 1. `results.csv`
Quantitative comparison of all models:
```
model,MAE,RMSE,MAPE,n_forecasts
Ridge,0.3245,0.4123,12.34,200
Gradient Boosting,0.3401,0.4287,13.01,200
...
```

### 2. `pred_vs_actual.png`
Time series plot showing:
- Actual inflation (black line)
- Predictions from each model (colored dashed lines)

### 3. `error_over_time.png`
Analysis of forecast errors:
- Raw errors (over/under predictions)
- Absolute errors over time

### 4. `report.md`
Detailed written analysis with:
- Methodology summary
- Results interpretation
- Model insights
- Limitations and future work

## 🔒 Data Leakage Prevention

This project implements strict measures to prevent data leakage:

1. **Feature Engineering**: All lag features use only past values available at prediction time
2. **Scaling**: StandardScaler fitted only on training data using sklearn Pipelines
3. **Walk-Forward Validation**: Models trained only on past data, never seeing future values
4. **No Look-Ahead**: Feature creation happens independently in each training window

**Example**: To predict inflation in March 2010:
- Training data: All months up to February 2010
- Features: Lags of Jan 2010, Dec 2009, etc.
- Scaler: Fit on training data only
- Prediction: March 2010 (one month ahead)

## 🔧 Extending the Project

### Add More Features
```python
# In src/features.py, extend create_lag_features():
# - Rolling statistics (mean, std over windows)
# - Seasonal differencing
# - External indicators (unemployment, GDP growth)
```

### Try Different Models
```python
# In src/models.py, add new model classes:
# - XGBoost
# - LSTM neural networks
# - Prophet
# - ARIMA/SARIMA
```

### Multi-Horizon Forecasting
```python
# In src/backtest.py, modify WalkForwardBacktest:
# - Change horizon parameter to 3, 6, 12 months
# - Adjust evaluation accordingly
```

### Add More Series
```python
# In scripts/run_pipeline.py:
# - Forecast multiple economic indicators
# - Compare correlations
# - Build multivariate VAR models
```

## 📚 References

- **FRED API**: https://fred.stlouisfed.org/
- **Time Series Cross-Validation**: https://scikit-learn.org/stable/modules/cross_validation.html#time-series-split
- **Forecasting Principles**: Hyndman & Athanasopoulos, "Forecasting: Principles and Practice"

## 🤝 Contributing

This is a portfolio project, but suggestions and improvements are welcome:
1. Fork the repository
2. Create a feature branch
3. Submit a pull request with clear description

## 📄 License

MIT License - feel free to use this project for learning and portfolio purposes.

## 👤 Author

Created as a portfolio piece demonstrating:
- Time series forecasting best practices
- Proper ML experiment design
- Production-quality code organization
- Data leakage prevention
- Clear technical communication

---

**Note**: This project prioritizes correctness and reproducibility over bleeding-edge performance. The goal is to demonstrate solid fundamentals that can be built upon for more sophisticated applications.
