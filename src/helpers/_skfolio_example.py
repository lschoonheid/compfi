import pandas as pd
from skfolio.datasets import load_sp500_dataset, load_sp500_implied_vol_dataset
from skfolio.preprocessing import prices_to_returns

if __name__ == "__main__":
    prices = load_sp500_dataset()
    implied_vol = load_sp500_implied_vol_dataset()
    X = prices_to_returns(prices)
    X = X.loc["2010":]  # pyright: ignore[reportAttributeAccessIssue]
    implied_vol.tail()
