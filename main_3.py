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

DEFAULT_PLOT_DIR = "results/Part3"
DEFAULT_RESULTS_DIR = "results/Part3"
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


# ─── Step 2: Contract time series and one-day option changes ─────────────────


def compute_delta_V(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each contract (identified by symbol), compute one-day changes:
        Delta_V_t = V_{t+1} - V_t
    Keep only observations for which both V_t and V_{t+1} exist.
    """
    # Sort by contract and date to ensure correct diff
    df = df.sort_values(["symbol", "date"]).copy()

    # Within each contract, compute next-day V and next-day date
    df["V_next"] = df.groupby("symbol")["V"].shift(-1)
    df["date_next"] = df.groupby("symbol")["date"].shift(-1)

    # Delta_V is valid only when the next observation is exactly 1 trading day later
    # We verify continuity: date_next must be the immediate next trading date
    trading_dates = sorted(df["date"].unique())
    next_date_map = {d: trading_dates[i + 1] for i, d in enumerate(trading_dates[:-1])}

    df["expected_next"] = df["date"].map(next_date_map)
    df["delta_V"] = df["V_next"] - df["V"]

    # Keep only rows where next observation is the consecutive trading day
    df = df[df["date_next"] == df["expected_next"]].copy()
    df = df.drop(columns=["V_next", "date_next", "expected_next"])

    n_contracts = df["symbol"].nunique()
    print(f"\n--- Step 2 Report ---")
    print(f"Rows with valid delta_V:  {len(df)}")
    print(f"Unique contracts retained: {n_contracts}")
    print(f"\nSummary statistics — V_t:")
    print(df["V"].describe().round(4))
    print(f"\nSummary statistics — delta_V:")
    print(df["delta_V"].describe().round(4))

    return df


# ─── Step 3: Underlying SPX merge and one-day changes ────────────────────────


def load_spx_and_merge(df: pd.DataFrame, plot_dir: str) -> pd.DataFrame:
    """
    Download SPX close series from Stooq for 2023-02-01 to 2023-03-02
    (one extra day needed to compute Delta_S on 2023-02-28).
    Compute Delta_S_t = S_{t+1} - S_t and merge into option panel by date.
    """
    # Download SPX
    start = "2023-02-01"
    end = "2023-03-02"  # one extra day after 2023-02-28
    d1 = pd.Timestamp(start).strftime("%Y%m%d")
    d2 = pd.Timestamp(end).strftime("%Y%m%d")
    url = f"https://stooq.com/q/d/l/?s=^spx&d1={d1}&d2={d2}&i=d"

    spx = pd.read_csv(url, parse_dates=["Date"]).sort_values("Date")
    spx = spx.set_index("Date")[["Close"]].rename(columns={"Close": "S"})
    spx["delta_S"] = spx["S"].diff().shift(-1)  # Delta_S_t = S_{t+1} - S_t
    spx = spx.dropna(subset=["delta_S"])

    print(f"\n--- Step 3 Report ---")
    print(f"SPX trading days loaded: {len(spx)}")
    print(f"\nSummary statistics — S_t:")
    print(spx["S"].describe().round(2))
    print(f"\nSummary statistics — Delta_S_t:")
    print(spx["delta_S"].describe().round(4))

    # Merge into option panel by date
    df = df.merge(spx, left_on="date", right_index=True, how="left")

    # Coverage check
    matched = df["S"].notna().mean()
    print(f"\nMerge coverage (option rows with valid S and Delta_S): {matched:.2%}")
    n_missing = df["S"].isna().sum()
    if n_missing > 0:
        print(f"WARNING: {n_missing} rows did not match to SPX data")

    # ── Plots ─────────────────────────────────────────────────────────────────
    os.makedirs(plot_dir, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax1.plot(spx.index, spx["S"], color="steelblue", linewidth=1.2)
    ax1.set_title("SPX Close Price $S_t$ — February 2023")
    ax1.set_ylabel("Index Points")
    ax1.grid(alpha=0.4)

    colors = ["green" if x >= 0 else "red" for x in spx["delta_S"]]
    ax2.bar(spx.index, spx["delta_S"], color=colors, alpha=0.8, width=0.6)
    ax2.axhline(0, color="black", linewidth=0.7)
    ax2.set_title(r"SPX Daily Change $\Delta S_t = S_{t+1} - S_t$")
    ax2.set_ylabel("Index Points")
    ax2.grid(alpha=0.4)

    fig.suptitle(
        "SPX Underlying Series — February 2023", fontsize=14, fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(f"{plot_dir}/spx_series.png", bbox_inches="tight")
    plt.close(fig)
    print("SPX plot saved.")

    return df


# ─── Step 4: NSS daily risk-free curve stripping ─────────────────────────────

_TREASURY_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/"
    "interest-rates/daily-treasury-rate-archives/"
    "par-yield-curve-rates-2020-2023.csv"
)
_TREASURY_COLS = [
    "1 mo",
    "2 mo",
    "3 mo",
    "6 mo",
    "1 yr",
    "2 yr",
    "3 yr",
    "5 yr",
    "7 yr",
    "10 yr",
    "20 yr",
    "30 yr",
]
_TENORS = [1 / 12, 2 / 12, 3 / 12, 6 / 12, 1, 2, 3, 5, 7, 10, 20, 30]


def _nss_g1(tau: np.ndarray, lam: float) -> np.ndarray:
    """g1(tau, lam) = (1 - exp(-tau/lam)) / (tau/lam); limit 1.0 at tau=0."""
    x = tau / lam
    return np.where(x < 1e-8, 1.0, (1.0 - np.exp(-x)) / x)


def _nss_g2(tau: np.ndarray, lam: float) -> np.ndarray:
    """g2(tau, lam) = g1 - exp(-tau/lam); limit 0.0 at tau=0."""
    x = tau / lam
    return np.where(x < 1e-8, 0.0, (1.0 - np.exp(-x)) / x - np.exp(-x))


def regressor_matrix(m: np.ndarray, tau1: float, tau2: float) -> np.ndarray:
    """NSS design matrix of shape (len(m), 4): [1, g1(tau1), g2(tau1), g2(tau2)]."""
    return np.column_stack(
        [
            np.ones(len(m)),
            _nss_g1(m, tau1),
            _nss_g2(m, tau1),
            _nss_g2(m, tau2),
        ]
    )


def fit_nss_date(
    y_obs: np.ndarray,
    tenors: np.ndarray,
    tau1_grid: np.ndarray,
    tau2_grid: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Grid search over (tau1, tau2) to minimise OLS SSE. Returns (beta, tau1_best, tau2_best)."""
    valid = np.isfinite(y_obs)
    m_v, y_v = tenors[valid], y_obs[valid]

    best_sse = np.inf
    best_beta = np.zeros(4)
    best_tau1, best_tau2 = tau1_grid[0], tau2_grid[-1]

    for tau1 in tau1_grid:
        for tau2 in tau2_grid:
            if tau2 < tau1:
                continue
            X = regressor_matrix(m_v, tau1, tau2)
            beta, _, _, _ = np.linalg.lstsq(X, y_v, rcond=None)
            sse = float(np.sum((y_v - X @ beta) ** 2))
            if sse < best_sse:
                best_sse = sse
                best_beta = beta
                best_tau1, best_tau2 = tau1, tau2

    return best_beta, best_tau1, best_tau2


def eval_nss(tau: float, beta: np.ndarray, tau1: float, tau2: float) -> float:
    """Evaluate fitted NSS yield at a single maturity tau."""
    return float(regressor_matrix(np.array([max(tau, 1e-8)]), tau1, tau2) @ beta)


def load_treasury_yields(option_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Download US Treasury par yields, convert to decimals, forward-fill to
    option trading dates. Returns DataFrame indexed by option dates with
    columns = _TENORS (floats).
    """
    tsy = pd.read_csv(_TREASURY_URL)
    tsy["date"] = pd.to_datetime(tsy["date"], format="%m/%d/%Y").dt.normalize()
    for col in _TREASURY_COLS:
        tsy[col] = pd.to_numeric(tsy[col], errors="coerce") / 100.0
    tsy = (
        tsy.dropna(subset=_TREASURY_COLS, how="all")
        .sort_values("date")
        .reset_index(drop=True)
    )

    tsy_slim = tsy[["date"] + _TREASURY_COLS].copy()
    tsy_slim.columns = ["date"] + _TENORS  # type: ignore[assignment]

    opt_df = pd.DataFrame({"date": pd.DatetimeIndex(option_dates)})
    aligned = pd.merge_asof(opt_df, tsy_slim, on="date", direction="backward")

    # If any option date precedes all Treasury dates, fill from earliest row
    if aligned[_TENORS[0]].isna().any():
        earliest = tsy_slim.iloc[0]
        for col in _TENORS:
            aligned[col] = aligned[col].fillna(earliest[col])

    return aligned.set_index("date")


def strip_nss_and_attach(df: pd.DataFrame, plot_dir: str) -> pd.DataFrame:
    """Calibrate daily NSS curves and attach r (cc zero rate), P, F to the option panel."""
    option_dates = pd.DatetimeIndex(sorted(df["date"].unique()))
    tenors_arr = np.array(_TENORS)

    # Step 4A
    yields_df = load_treasury_yields(option_dates)

    tau1_grid = np.linspace(0.1, 5.0, 25)
    tau2_grid = np.linspace(0.1, 10.0, 25)

    # Step 4C: one NSS calibration per trading date
    nss_params: dict = {}
    for date in option_dates:
        y_obs = yields_df.loc[date, _TENORS].values.astype(float)
        beta, tau1_best, tau2_best = fit_nss_date(
            y_obs, tenors_arr, tau1_grid, tau2_grid
        )
        nss_params[date] = (beta, tau1_best, tau2_best)

    print(f"\n--- Step 4 Report ---")
    print(f"NSS calibrated for {len(nss_params)} trading dates.")

    # Steps 4D + 4E: vectorised evaluation per date
    df = df.copy()
    df["r"] = np.nan
    df["P"] = np.nan
    df["F"] = np.nan

    for date in option_dates:
        mask = df["date"] == date
        beta, tau1, tau2 = nss_params[date]
        taus = np.maximum(df.loc[mask, "tau"].values.astype(float), 1 / 365)
        X = regressor_matrix(taus, tau1, tau2)
        y_hats = X @ beta
        rts = 2 * np.log(1 + y_hats / 2)  # par → continuously compounded
        Pts = np.exp(-rts * taus)
        Fts = df.loc[mask, "S"].values.astype(float) * np.exp(rts * taus)
        df.loc[mask, "r"] = rts
        df.loc[mask, "P"] = Pts
        df.loc[mask, "F"] = Fts

    # Required reporting
    r_s = df["r"].dropna()
    print(f"\nSummary of r (cc zero rate):")
    print(
        f"  min={r_s.min():.4f},  25th={r_s.quantile(0.25):.4f},  "
        f"median={r_s.median():.4f},  75th={r_s.quantile(0.75):.4f},  max={r_s.max():.4f}"
    )
    n_finite = int(df[["r", "P"]].notna().all(axis=1).sum())
    print(f"Rows with finite r and P: {n_finite} / {len(df)}")
    n_neg = int((df["r"] <= 0).sum())
    if n_neg > 0:
        print(f"WARNING: {n_neg} rows with r <= 0")
    else:
        print("All r values are positive.")

    # Plot NSS curve for last trading date (2023-02-28)
    last_date = option_dates[-1]
    beta_last, tau1_last, tau2_last = nss_params[last_date]

    tau_plot = np.linspace(1 / 365, 30.0, 500)
    y_plot = regressor_matrix(tau_plot, tau1_last, tau2_last) @ beta_last
    r_plot = 2 * np.log(1 + y_plot / 2) * 100  # % zero rate

    y_obs_last = yields_df.loc[last_date, _TENORS].values.astype(float)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(
        tau_plot, r_plot, color="steelblue", linewidth=1.8, label="NSS fitted zero rate"
    )
    ax.scatter(
        tenors_arr,
        y_obs_last * 100,
        color="tomato",
        s=55,
        zorder=5,
        label="Treasury par yields",
    )
    ax.set_title("NSS Fitted Zero-Rate Curve — 2023-02-28")
    ax.set_xlabel("Maturity tau (years)")
    ax.set_ylabel("Zero rate r_t(tau) (%)")
    # ax.set_xlim(0, 2)
    ax.legend()
    ax.grid(alpha=0.4)
    fig.tight_layout()
    os.makedirs(plot_dir, exist_ok=True)
    fig.savefig(f"{plot_dir}/nss_curve_20230228.png", bbox_inches="tight")
    plt.close(fig)
    print("NSS curve plot saved.")
    print(sorted(df["date"].unique()))

    return df


# ─── Entrypoint ───────────────────────────────────────────────────────────────


def main():
    os.makedirs(DEFAULT_PLOT_DIR, exist_ok=True)
    os.makedirs(DEFAULT_RESULTS_DIR, exist_ok=True)

    # Step 1
    df = load_and_clean_options(f"{DATA_DIR}/option20230201_20230228.csv")
    print(df.head())
    # Step 2
    df = compute_delta_V(df)
    # Step 3
    df = load_spx_and_merge(df, DEFAULT_PLOT_DIR)
    # Step 4
    df = strip_nss_and_attach(df, DEFAULT_PLOT_DIR)


if __name__ == "__main__":
    main()
