import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import minimize_scalar
from scipy.linalg import lstsq

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update(
    {
        "font.size": 12,
        "axes.titlesize": 13,
        "figure.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.4,
    }
)

DEFAULT_PLOT_DIR = "plots/part3"
DEFAULT_RESULTS_DIR = "results/part3"
DATA_DIR = "data"


# ─── Step 1: Data loading and cleaning ───────────────────────────────────────


def load_and_clean_options(path: str) -> pd.DataFrame:
    """
    Load WRDS SPX option panel and apply mandatory preprocessing:
    - Keep calls only (cp_flag == 'C')
    - Parse dates
    - Rescale strikes from raw units to index points (divide by 1000)
    - Construct midquote V_t = (bid + ask) / 2
    - Remove rows with missing or invalid implied volatility
    """
    df = pd.read_csv(path)
    n_raw = len(df)
    print(f"Rows loaded: {n_raw}")

    # Keep calls only
    df = df[df["cp_flag"] == "C"].copy()
    n_calls = len(df)
    print(f"Rows after keeping calls only: {n_calls}")

    # Parse dates
    df["date"] = pd.to_datetime(df["date"])
    df["exdate"] = pd.to_datetime(df["exdate"])

    # Rescale strikes: WRDS stores strikes in raw units → divide by 1000
    df["strike"] = df["strike_price"] / 1000.0

    # Midquote V_t = (bid + ask) / 2
    df["V"] = (df["best_bid"] + df["best_offer"]) / 2.0

    # Days to expiration and year fraction
    df["D"] = (df["exdate"] - df["date"]).dt.days
    df["tau"] = df["D"] / 365.0

    # Remove missing or invalid implied volatility
    n_before_iv = len(df)
    df = df[df["impl_volatility"].notna() & (df["impl_volatility"] > 0)].copy()
    n_after_iv = len(df)
    print(
        f"Rows after removing invalid IV: {n_after_iv}  "
        f"(dropped {n_before_iv - n_after_iv})"
    )

    # ── Required reporting ────────────────────────────────────────────────────
    print(f"\n--- Step 1 Report ---")
    print(f"Raw rows:               {n_raw}")
    print(
        f"After calls filter:     {n_calls}  " f"(dropped {n_raw - n_calls} puts/other)"
    )
    print(f"After IV filter:        {n_after_iv}")
    print(f"Unique trading dates:   {df['date'].nunique()}")
    print(f"Unique expiries:        {df['exdate'].nunique()}")

    # Missing rates
    for col, name in [
        ("V", "V_t"),
        ("impl_volatility", "sigma_mkt"),
        ("delta", "delta"),
    ]:
        miss = df[col].isna().mean()
        print(f"Missing rate {name}:     {miss:.4%}")

    # Final columns kept
    keep = [
        "date",
        "exdate",
        "symbol",
        "strike",
        "V",
        "impl_volatility",
        "delta",
        "D",
        "tau",
        "best_bid",
        "best_offer",
    ]
    df = df[keep].reset_index(drop=True)
    print(f"\nFinal columns: {keep}")

    return df


# ─── Entrypoint ───────────────────────────────────────────────────────────────


def main():
    os.makedirs(DEFAULT_PLOT_DIR, exist_ok=True)
    os.makedirs(DEFAULT_RESULTS_DIR, exist_ok=True)

    # Step 1
    df = load_and_clean_options(f"{DATA_DIR}/option20230201_20230228.csv")
    print(df.head())


if __name__ == "__main__":
    main()
