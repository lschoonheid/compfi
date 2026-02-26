import datetime as dt
import pandas as pd
import yfinance as yf


def download_prices_yahoo(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Download daily OHLCV from Yahoo Finance using yfinance.
    For US stocks, Yahoo Finance often uses the format ’AAPL.US’.
    """
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)

    candidates = [ticker, ticker.upper(), f"{ticker.upper()}.US", f"{ticker.upper()}.US"]

    last_err = None
    for t in candidates:
        try:
            df = yf.download(t, start=start, end=end)
            if df is not None and not df.empty:
                # Yahoo Finance returns oldest->newest; ensure correct order
                df = df.sort_index()
                df.index = pd.to_datetime(df.index)
                return df
        except Exception as e:
            last_err = e

    raise RuntimeError(
        f"Failed to download data for {ticker} from Yahoo Finance. " f"Tried: {candidates}. Last error: {last_err}"
    )


if __name__ == "__main__":
    # Example usage:

    # -----------------------------
    # Parameters
    # -----------------------------
    ticker = "AAPL"
    start_date = "2010-01-01"
    end_date = dt.date.today().strftime("%Y-%m-%d")
    # -----------------------------
    # Download data (Stooq)
    # -----------------------------
    data = download_prices_yahoo(ticker, start_date, end_date)
    # Use Close (Stooq doesn’t always provide Adj Close)
    stock = data["Close"].astype(float)
