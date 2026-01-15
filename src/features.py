"""
Feature engineering module for time series forecasting.

Creates lag features while preventing data leakage.
"""
import pandas as pd
import numpy as np
from typing import List


def create_lag_features(
    df: pd.DataFrame,
    target_col: str = 'target',
    lags: List[int] = None,
    add_month_dummies: bool = True
) -> pd.DataFrame:
    """
    Create lag features for time series forecasting.

    IMPORTANT: For 1-step-ahead forecasting, lags represent AVAILABLE information.
    - lag_1 is the value from 1 period ago (available at time t to predict t+1)
    - lag_12 is the value from 12 periods ago

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with DatetimeIndex and target column
    target_col : str
        Name of the target column
    lags : List[int], optional
        List of lag periods (default: [1, 2, 3, 6, 12])
    add_month_dummies : bool
        Whether to add month-of-year one-hot encoding

    Returns
    -------
    pd.DataFrame
        DataFrame with lag features and target
    """
    if lags is None:
        lags = [1, 2, 3, 6, 12]

    df_features = df.copy()

    # Create lag features
    for lag in lags:
        df_features[f'lag_{lag}'] = df_features[target_col].shift(lag)

    # Add month dummies for seasonality
    if add_month_dummies:
        month = df_features.index.month
        for m in range(1, 13):
            df_features[f'month_{m}'] = (month == m).astype(int)

    # Drop rows with NaN values (from lagging)
    df_features = df_features.dropna()

    return df_features


def split_features_target(
    df: pd.DataFrame,
    target_col: str = 'target'
) -> tuple:
    """
    Split dataframe into features (X) and target (y).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with features and target
    target_col : str
        Name of the target column

    Returns
    -------
    tuple
        (X, y) where X is features DataFrame and y is target Series
    """
    y = df[target_col]
    X = df.drop(columns=[target_col])
    return X, y


if __name__ == "__main__":
    # Quick test
    from data import load_and_prepare_data

    _, inflation_df = load_and_prepare_data()
    print(f"Original data shape: {inflation_df.shape}")

    df_with_features = create_lag_features(inflation_df)
    print(f"\nData with features shape: {df_with_features.shape}")
    print(f"Columns: {df_with_features.columns.tolist()}")
    print(f"\nFirst few rows:\n{df_with_features.head()}")

    X, y = split_features_target(df_with_features)
    print(f"\nX shape: {X.shape}, y shape: {y.shape}")
