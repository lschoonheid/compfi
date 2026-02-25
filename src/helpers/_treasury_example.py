import pandas as pd

if __name__ == "__main__":
    url = (
        "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
        "daily-treasury-rate-archives/par-yield-curve-rates-2020-2023.csv"
    )

    treasury = pd.read_csv(url)
    treasury["date"] = pd.to_datetime(treasury["date"]).dt.normalize()
