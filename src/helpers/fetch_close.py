import numpy as np
import pandas as pd
import datetime
import math
from pandas_datareader import data as pdr


def fetch_spx_close(start_date, end_date):
    """
    Fetch an SPX-like daily close series.
    Primary: FRED SP500
    Fallback: Stooq ˆSPX
    Returns a DataFrame with a ’Close’ column and DatetimeIndex.
    """
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)

    # Try FRED first
    try:
        df = pdr.DataReader("SP500", "fred", start, end)
        df = df.rename(columns={"SP500": "Close"}).dropna()
        df.index = pd.to_datetime(df.index)
        return df
    except Exception:
        pass

    # Fallback: Stooq
    df = pdr.DataReader("ˆSPX", "stooq", start, end)
    df = df.sort_index()
    df.index = pd.to_datetime(df.index)
    return df[["Close"]].dropna()


def fetch_vix_close(start_date, end_date):
    """
    Fetch daily VIX close series.
    Primary: FRED VIXCLS
    Fallback: Stooq VI.F (VIX)
    Returns a DataFrame with a ’Close’ column and DatetimeIndex.
    """
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)

    # Try FRED first
    try:
        df = pdr.DataReader("VIXCLS", "fred", start, end)
        df = df.rename(columns={"VIXCLS": "Close"}).dropna()
        df.index = pd.to_datetime(df.index)
        return df
    except Exception:
        pass

    # Fallback: Stooq (try common symbols)
    for sym in ["VI.F", "vi.f", "ˆVIX", "ˆvix"]:
        try:
            df = pdr.DataReader(sym, "stooq", start, end)
            df = df.sort_index()
            df.index = pd.to_datetime(df.index)
            if "Close" in df.columns and not df.empty:
                return df[["Close"]].dropna()
        except Exception:
            continue

    raise ValueError("No VIX data found from FRED or Stooq.")


if __name__ == "__main__":
    # Example usage:
    spx_symbol = "ˆSPX"
    today = pd.to_datetime("2025-03-05")  # Keep this fixed in your implementation
    end_date = today
    start_date = end_date - datetime.timedelta(days=365)

    spx_data = fetch_spx_close(start_date, end_date)
    if spx_data.empty:
        raise ValueError("No SPX data found from FRED/Stooq for this window.")

    lastBusDay = spx_data.index[-1]
    S0 = float(spx_data["Close"].iloc[-1])  # spot/closing price

    # Fetch VIX in a short window after lastBusDay (first available close)
    vix_data = fetch_vix_close(lastBusDay, lastBusDay + datetime.timedelta(days=30))
    if vix_data.empty:
        raise ValueError("No VIX data found from FRED/Stooq for this window.")

    vix_market = float(vix_data["Close"].iloc[0])

    # Fixed inputs (keep these fixed in your implementation)
    T = 30 / 365.0
    r = 0.02
    F0 = S0 * math.exp(r * T)  # forward approximation

    print("Last Bus Day:", lastBusDay)
    print("S0:", S0)
    print("VIX market close:", vix_market)
    print("F0:", F0)
