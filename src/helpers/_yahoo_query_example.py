import pandas as pd
from yahooquery import Ticker

if __name__ == "__main__":
    spx_ticker = Ticker("ˆSPX")

    # Option chain table (may be empty depending on data availability)
    oc = spx_ticker.option_chain

    if oc is None or (isinstance(oc, pd.DataFrame) and oc.empty):
        print("No option chain returned. If needed, use the CSVs provided on Canvas.")
    else:
        # Available expirations are contained in the MultiIndex level "expiration"
        expirations = oc.index.get_level_values("expiration").unique()  # pyright: ignore[reportAttributeAccessIssue]
        expirations = sorted(pd.to_datetime(expirations).strftime("%Y-%m-%d").tolist())
        print("Available expirations:", expirations)
        # Suppose the next expiration is "2025-04-03" expiry_date = "2025-04-03" # Fixed to approximate a 30-day horizon as per CBOE

        # If you cannot download the chain, use the CSVs on Canvas:
        # Call_option_data_2025-04-03.csv and Put_option_data_2025-04-03.csv
