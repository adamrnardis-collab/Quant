"""
Data module for fetching and preparing macroeconomic time series from FRED.
"""
import pandas as pd
import numpy as np
from pandas_datareader import data as pdr
from typing import Tuple
from datetime import datetime


def fetch_fred_series(
    series_id: str = "CPIAUCSL",
    start_date: str = "1990-01-01",
    end_date: str = None
) -> pd.Series:
    """
    Fetch a time series from FRED.

    Parameters
    ----------
    series_id : str
        FRED series identifier (default: CPIAUCSL for US CPI)
    start_date : str
        Start date in YYYY-MM-DD format
    end_date : str, optional
        End date in YYYY-MM-DD format (default: latest available)

    Returns
    -------
    pd.Series
        Time series with DatetimeIndex
    """
    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")

    data = pdr.DataReader(series_id, "fred", start_date, end_date)
    return data[series_id]


def transform_to_yoy_inflation(cpi: pd.Series) -> pd.Series:
    """
    Transform CPI to year-over-year inflation rate.

    Formula: 100 * (log(CPI_t) - log(CPI_{t-12}))

    Parameters
    ----------
    cpi : pd.Series
        Consumer Price Index time series

    Returns
    -------
    pd.Series
        YoY inflation rate (%)
    """
    log_cpi = np.log(cpi)
    yoy_inflation = 100 * (log_cpi - log_cpi.shift(12))
    return yoy_inflation.dropna()


def load_and_prepare_data(
    series_id: str = "CPIAUCSL",
    start_date: str = "1990-01-01",
    end_date: str = None
) -> Tuple[pd.Series, pd.DataFrame]:
    """
    Load CPI data from FRED and transform to YoY inflation.

    Returns both the raw CPI and the transformed inflation series.

    Parameters
    ----------
    series_id : str
        FRED series identifier
    start_date : str
        Start date
    end_date : str, optional
        End date

    Returns
    -------
    Tuple[pd.Series, pd.Series]
        (raw_cpi, yoy_inflation)
    """
    cpi = fetch_fred_series(series_id, start_date, end_date)
    inflation = transform_to_yoy_inflation(cpi)

    # Create a dataframe with the target variable
    df = pd.DataFrame({
        'target': inflation
    })

    return cpi, df


if __name__ == "__main__":
    # Quick test
    cpi, inflation_df = load_and_prepare_data()
    print(f"Data loaded: {len(inflation_df)} observations")
    print(f"Date range: {inflation_df.index[0]} to {inflation_df.index[-1]}")
    print(f"\nFirst few rows:\n{inflation_df.head()}")
    print(f"\nLast few rows:\n{inflation_df.tail()}")
    print(f"\nSummary statistics:\n{inflation_df.describe()}")
