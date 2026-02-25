import pandas as pd

if __name__ == "__main__":
    start = "2023-02-01"
    end = "2023-03-02"

    d1 = pd.Timestamp(start).strftime("%Y%m%d")

    d2 = pd.Timestamp(end).strftime("%Y%m%d")
    url = f"https://stooq.com/q/d/l/?s=ˆspx&d1={d1}&d2={d2}&i=d"
    df = pd.read_csv(url, parse_dates=["Date"]).sort_values("Date")

    SPX_price_series = df.set_index("Date")["Close"]
