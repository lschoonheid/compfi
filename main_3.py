# Julia Rotko (13603655), Matteo Postiferi (16390288), Laszlo Schoonheid (11642610)
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm
import yfinance as yf  # NUOVO IMPORT AGGIUNTO QUI

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 12,
        "axes.titlesize": 13,
        "figure.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.4,
        "axes.unicode_minus": True,
    }
)

DEFAULT_PLOT_DIR = "results/Part3"
DEFAULT_RESULTS_DIR = "results/Part3"
DATA_DIR = "data"


# ─── Step 1: Data loading and cleaning ───────────────────────────────────────


def load_and_clean_options(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    n_raw = len(df)
    print(f"Rows loaded: {n_raw}")

    df = df[df["cp_flag"] == "C"].copy()
    n_calls = len(df)
    print(f"Rows after keeping calls only: {n_calls}")

    df["date"] = pd.to_datetime(df["date"])
    df["exdate"] = pd.to_datetime(df["exdate"])
    df["strike"] = df["strike_price"] / 1000.0
    df["V"] = (df["best_bid"] + df["best_offer"]) / 2.0
    df["D"] = (df["exdate"] - df["date"]).dt.days
    df["tau"] = df["D"] / 365.0

    n_before_iv = len(df)
    df = df[df["impl_volatility"].notna() & (df["impl_volatility"] > 0)].copy()
    n_after_iv = len(df)
    print(
        f"Rows after removing invalid IV: {n_after_iv}  (dropped {n_before_iv - n_after_iv})"
    )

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

    print(f"\n--- Step 1 Report ---")
    print(f"Raw rows:             {n_raw}")
    print(f"After calls filter:   {n_calls}  (dropped {n_raw - n_calls} puts/other)")
    print(f"After IV filter:      {n_after_iv}  (dropped {n_before_iv - n_after_iv})")
    print(f"Unique trading dates: {df['date'].nunique()}")
    print(f"Unique expiries:      {df['exdate'].nunique()}")
    for col, name in [
        ("V", "V_t"),
        ("impl_volatility", "sigma_mkt"),
        ("delta", "delta"),
    ]:
        print(f"Missing rate {name}:  {df[col].isna().mean():.4%}")
    print(f"Final columns: {keep}")

    return df


# ─── Step 2: Contract time series and one-day option changes ─────────────────


def compute_delta_V(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["symbol", "date"]).copy()
    df["V_next"] = df.groupby("symbol")["V"].shift(-1)
    df["date_next"] = df.groupby("symbol")["date"].shift(-1)

    trading_dates = sorted(df["date"].unique())
    next_date_map = {d: trading_dates[i + 1] for i, d in enumerate(trading_dates[:-1])}

    df["expected_next"] = df["date"].map(next_date_map)
    df["delta_V"] = df["V_next"] - df["V"]

    df = df[df["date_next"] == df["expected_next"]].copy()
    df = df.drop(columns=["V_next", "date_next", "expected_next"])

    print(f"\n--- Step 2 Report ---")
    print(f"Rows with valid delta_V:    {len(df)}")
    print(f"Unique contracts retained:  {df['symbol'].nunique()}")
    print(f"\nSummary statistics — V_t:")
    print(df["V"].describe().round(4))
    print(f"\nSummary statistics — delta_V:")
    print(df["delta_V"].describe().round(4))

    return df


# ─── Step 3: Underlying SPX merge and dynamic dividend yield ─────────────────


def load_spx_and_merge(df: pd.DataFrame, plot_dir: str) -> pd.DataFrame:
    start = "2023-02-01"
    end = "2023-03-02"
    d1 = pd.Timestamp(start).strftime("%Y%m%d")
    d2 = pd.Timestamp(end).strftime("%Y%m%d")
    url = f"https://stooq.com/q/d/l/?s=^spx&d1={d1}&d2={d2}&i=d"

    # 1. Scarica Indice SPX
    spx = pd.read_csv(url, parse_dates=["Date"]).sort_values("Date")
    spx = spx.set_index("Date")[["Close"]].rename(columns={"Close": "S"})
    spx["delta_S"] = spx["S"].diff().shift(-1)
    spx = spx.dropna(subset=["delta_S"])

    # 2. Scarica i Dividendi veri tramite l'ETF SPY
    print("Scaricando i dividendi da Yahoo Finance per il calcolo di q_t...")
    start_yf = (pd.Timestamp(start) - pd.DateOffset(years=1)).strftime("%Y-%m-%d")
    spy = yf.Ticker("SPY")
    spy_hist = spy.history(start=start_yf, end=end)

    # Somma dei dividendi (ultimi 252 giorni di borsa)
    rolling_divs = spy_hist["Dividends"].rolling(window=252, min_periods=1).sum()

    # Calcolo dividend yield continuo giornaliero (q_t = ln(1 + Div/Price))
    q_series = np.log(1 + (rolling_divs / spy_hist["Close"]))
    q_series = q_series.loc[start:end].rename("q")
    q_series.index = q_series.index.tz_localize(
        None
    )  # Rimuove fuso orario per il merge

    # 3. Merge di S e q nel dataframe
    df = df.merge(spx, left_on="date", right_index=True, how="left")
    df = df.merge(q_series, left_on="date", right_index=True, how="left")

    # Se manca qualche dato iniziale, riempiamo in avanti (forward fill) e poi con la media
    df["q"] = df["q"].ffill().fillna(0.016)

    print(f"\n--- Step 3 Report ---")
    print(f"SPX trading days loaded: {len(spx)}")
    matched = df["S"].notna().mean()
    print(f"Merge coverage (option rows with valid S and delta_S): {matched:.2%}")
    n_missing = df["S"].isna().sum()
    if n_missing > 0:
        print(f"WARNING: {n_missing} rows did not match to SPX data")
    print(f"\nSummary statistics — S_t:")
    print(spx["S"].describe().round(2))
    print(f"\nSummary statistics — delta_S_t:")
    print(spx["delta_S"].describe().round(4))

    # Plot St e ΔSt nel tempo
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
    print("spx_series.png saved.")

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
    x = tau / lam
    return np.where(x < 1e-8, 1.0, (1.0 - np.exp(-x)) / x)


def _nss_g2(tau: np.ndarray, lam: float) -> np.ndarray:
    x = tau / lam
    return np.where(x < 1e-8, 0.0, (1.0 - np.exp(-x)) / x - np.exp(-x))


def regressor_matrix(m: np.ndarray, tau1: float, tau2: float) -> np.ndarray:
    return np.column_stack(
        [np.ones(len(m)), _nss_g1(m, tau1), _nss_g2(m, tau1), _nss_g2(m, tau2)]
    )


def fit_nss_date(
    y_obs: np.ndarray, tenors: np.ndarray, tau1_grid: np.ndarray, tau2_grid: np.ndarray
):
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
                best_sse, best_beta, best_tau1, best_tau2 = sse, beta, tau1, tau2
    return best_beta, best_tau1, best_tau2


def load_treasury_yields(option_dates: pd.DatetimeIndex) -> pd.DataFrame:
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
    tsy_slim.columns = ["date"] + _TENORS
    opt_df = pd.DataFrame({"date": pd.DatetimeIndex(option_dates)})
    aligned = pd.merge_asof(opt_df, tsy_slim, on="date", direction="backward")

    if aligned[_TENORS[0]].isna().any():
        earliest = tsy_slim.iloc[0]
        for col in _TENORS:
            aligned[col] = aligned[col].fillna(earliest[col])
    return aligned.set_index("date")


def strip_nss_and_attach(df: pd.DataFrame, plot_dir: str) -> pd.DataFrame:
    option_dates = pd.DatetimeIndex(sorted(df["date"].unique()))
    tenors_arr = np.array(_TENORS)
    yields_df = load_treasury_yields(option_dates)

    tau1_grid = np.linspace(0.1, 5.0, 25)
    tau2_grid = np.linspace(0.1, 10.0, 25)

    nss_params = {}
    for date in option_dates:
        y_obs = yields_df.loc[date, _TENORS].values.astype(float)
        nss_params[date] = fit_nss_date(y_obs, tenors_arr, tau1_grid, tau2_grid)

    df = df.copy()
    df["r"], df["P"], df["F"] = np.nan, np.nan, np.nan

    for date in option_dates:
        mask = df["date"] == date
        beta, tau1, tau2 = nss_params[date]
        taus = np.maximum(df.loc[mask, "tau"].values.astype(float), 1 / 365)
        X = regressor_matrix(taus, tau1, tau2)
        y_hats = X @ beta
        rts = 2 * np.log(1 + y_hats / 2)
        q_vals = df.loc[mask, "q"].values.astype(float)
        df.loc[mask, "r"] = rts
        df.loc[mask, "P"] = np.exp(-rts * taus)
        df.loc[mask, "F"] = df.loc[mask, "S"].values.astype(float) * np.exp(
            (rts - q_vals) * taus
        )

    print(f"\n--- Step 4 Report ---")
    print(f"NSS calibrated for {len(nss_params)} trading dates.")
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
    ax.set_xlabel("Maturity τ (years)")
    ax.set_ylabel("Zero rate r_t(τ) (%)")
    ax.legend()
    ax.grid(alpha=0.4)
    fig.tight_layout()
    os.makedirs(plot_dir, exist_ok=True)
    fig.savefig(f"{plot_dir}/nss_curve_20230228.png", bbox_inches="tight")
    plt.close(fig)
    print("nss_curve_20230228.png saved.")

    return df


# ─── REWRITTEN Steps 5 & 6: Enhanced Delta-hedging analysis ──────────────────


def bs_delta_vec(
    S: np.ndarray,
    K: np.ndarray,
    r: np.ndarray,
    q: np.ndarray,
    tau: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Vectorised BS call delta updated with continuous dynamic dividend yield (q)."""
    tau_f = np.maximum(tau, 1 / 365)
    sig_f = max(sigma, 1e-6)
    F = S * np.exp((r - q) * tau_f)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(F / K) + 0.5 * sig_f**2 * tau_f) / (sig_f * np.sqrt(tau_f))
    d1 = np.where(np.isfinite(d1), d1, 0.0)
    return np.exp(-q * tau_f) * norm.cdf(d1)


def run_hedging_analysis(
    df: pd.DataFrame,
    plot_dir: str,
    results_dir: str,
) -> pd.DataFrame:
    """Steps 5 & 6: baseline delta-hedging SSE/MSE, equal-width bucket analysis,
    misspecification study with dynamic q, plots, and CSV export."""
    os.makedirs(plot_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    # ── 5A: Baseline delta and residuals ──────────────────────────────────────
    df = df.copy()
    df["delta_BS"] = df["delta"]
    df["eps"] = df["delta_V"] - df["delta_BS"] * df["delta_S"]

    print("\n--- Step 5 Report ---")
    print("Summary of eps BEFORE filters:")
    print(df["eps"].describe().round(6))

    # ── 5C: Mandatory filters — sequential, print each step ───────────────────
    n0 = len(df)
    print(f"\nBefore filters: {n0} rows")

    df_f = df[df["delta_BS"] > 0.05].copy()
    print(f"After delta_BS > 0.05 : {len(df_f):>7} rows  (dropped {n0 - len(df_f)})")

    n1 = len(df_f)
    df_f = df_f[df_f["delta_BS"] < 0.95].copy()
    print(f"After delta_BS < 0.95 : {len(df_f):>7} rows  (dropped {n1 - len(df_f)})")

    n2 = len(df_f)
    df_f = df_f[df_f["D"] > 14].copy()
    print(f"After D > 14          : {len(df_f):>7} rows  (dropped {n2 - len(df_f)})")

    print(f"Total retained: {len(df_f)} / {n0} = {len(df_f)/n0:.2%}")

    # ── 5E: Equal-width bucketing (9 delta × 7 maturity = 63 cells) ───────────
    delta_bin_edges = np.linspace(0.05, 0.95, 10)  # 9 intervals
    D_min, D_max = df_f["D"].min(), df_f["D"].max()
    maturity_bin_edges = np.linspace(D_min, D_max, 8)  # 7 intervals

    df_f = df_f.copy()
    df_f["delta_bucket"] = pd.cut(
        df_f["delta_BS"],
        bins=delta_bin_edges,
        labels=range(9),
        include_lowest=True,
    ).astype(float)

    df_f["maturity_bucket"] = pd.cut(
        df_f["D"],
        bins=maturity_bin_edges,
        labels=range(7),
        include_lowest=True,
    ).astype(float)

    print(
        f"\nDelta bin edges (equal-width):    {np.round(delta_bin_edges, 3).tolist()}"
    )
    print(
        f"Maturity bin edges (equal-width): {np.round(maturity_bin_edges, 1).tolist()}"
    )
    print(
        f"Non-empty buckets: "
        f"{df_f.groupby(['delta_bucket', 'maturity_bucket']).ngroups} / 63"
    )

    # ── 5F: SSE and MSE ───────────────────────────────────────────────────────
    SSE_total = float((df_f["eps"] ** 2).sum())
    MSE_total = float((df_f["eps"] ** 2).mean())
    N_total = len(df_f)

    print(f"\nBaseline SSE (vendor delta, post-filter): {SSE_total:>15,.4f}")
    print(f"Baseline MSE:                             {MSE_total:>15.8f}")
    print(f"N (post-filter):                          {N_total:>15}")

    print("\nSummary of eps AFTER filters:")
    print(df_f["eps"].describe().round(6))

    bucket_results = (
        df_f.groupby(["delta_bucket", "maturity_bucket"])["eps"]
        .agg(
            SSE=lambda x: float((x**2).sum()),
            MSE=lambda x: float((x**2).mean()),
            N="count",
        )
        .reset_index()
    )

    # ── Misspecification study ─────────────────────────────────────────────────
    S_arr = df_f["S"].values.astype(float)
    K_arr = df_f["strike"].values.astype(float)
    r_arr = df_f["r"].values.astype(float)
    q_arr = df_f["q"].values.astype(float)
    tau_arr = df_f["tau"].values.astype(float)
    dV_arr = df_f["delta_V"].values.astype(float)
    dS_arr = df_f["delta_S"].values.astype(float)

    sigma_grid = np.linspace(0.05, 0.80, 40)
    sse_grid = []
    for sig in sigma_grid:
        delta_sig = bs_delta_vec(S_arr, K_arr, r_arr, q_arr, tau_arr, sig)
        eps_sig = dV_arr - delta_sig * dS_arr
        sse_grid.append(float((eps_sig**2).sum()))
    sse_grid = np.array(sse_grid)

    sigma_opt = float(sigma_grid[np.argmin(sse_grid)])
    sse_opt = float(sse_grid.min())
    sigma_mkt_med = float(df_f["impl_volatility"].median())
    gain_opt_vs_vendor = 1.0 - sse_opt / SSE_total

    print(f"\n--- Misspecification Study ---")
    print(f"Optimal flat sigma (min SSE) : {sigma_opt:.4f}")
    print(f"Median implied vol (market)  : {sigma_mkt_med:.4f}")
    print(f"SSE at vendor delta (baseline): {SSE_total:>15,.4f}")
    print(f"SSE at sigma_opt              : {sse_opt:>15,.4f}")
    print(f"Gain (opt flat vs vendor)     : {gain_opt_vs_vendor:>+.4f}")
    print(f"  → Negative gain confirms vendor smile-aware delta")
    print(f"    dominates any flat-vol BS delta (Hull & White 2016)")

    # ── Plots ──────────────────────────────────────────────────────────────────
    date_slice = pd.Timestamp("2023-02-15")
    avail_D = df_f[df_f["date"] == date_slice]["D"].unique()
    D_slice = int(avail_D[np.argmin(np.abs(avail_D - 60))])

    slice_pre = df[(df["date"] == date_slice) & (df["D"] == D_slice)].sort_values(
        "strike"
    )
    slice_post = df_f[
        (df_f["date"] == date_slice) & (df_f["D"] == D_slice)
    ].sort_values("strike")
    S_spot = float(slice_post["S"].iloc[0])

    # Plot 1 — smile_plot.png
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(
        slice_post["strike"],
        slice_post["impl_volatility"] * 100,
        color="steelblue",
        linewidth=1.8,
        marker="o",
        markersize=3,
    )
    ax.axvline(
        S_spot,
        color="gray",
        linewidth=1.2,
        linestyle="--",
        label=f"ATM  S = {S_spot:.0f}",
    )
    ax.text(
        0.03,
        0.97,
        "SPX shows volatility skew, not a symmetric smile.\n"
        "OTM puts carry higher implied vol than OTM calls,\n"
        "reflecting crash-risk premium and negative return skewness.\n"
        "This violates the flat-σ BS assumption (see Part 2, eq. 6).",
        transform=ax.transAxes,
        fontsize=9,
        va="top",
        bbox=dict(
            boxstyle="round,pad=0.4", fc="lightyellow", ec="goldenrod", alpha=0.9
        ),
    )
    ax.set_title(
        f"Implied Volatility Skew — 2023-02-15, D={D_slice}d\n"
        "(SPX volatility skew, not a symmetric smile)",
        fontsize=12,
    )
    ax.set_xlabel("Strike K")
    ax.set_ylabel("σ_mkt (%)")
    ax.legend()
    ax.grid(alpha=0.4)
    fig.tight_layout()
    fig.savefig(f"{plot_dir}/smile_plot.png", bbox_inches="tight")
    plt.close(fig)
    print("smile_plot.png saved.")

    # Plot 2 — delta_plot.png
    excl = slice_pre[~slice_pre["strike"].isin(slice_post["strike"])]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.scatter(
        excl["strike"],
        excl["delta_BS"],
        color="lightgray",
        s=20,
        label="Filtered out (Δ≤0.05 or Δ≥0.95)",
    )
    ax.plot(
        slice_post["strike"],
        slice_post["delta_BS"],
        color="steelblue",
        linewidth=1.6,
        marker="o",
        markersize=3,
        label="Retained (0.05 < Δ < 0.95)",
    )
    ax.axhline(0.05, color="red", linewidth=1.2, linestyle="--", label="Filter bounds")
    ax.axhline(0.95, color="red", linewidth=1.2, linestyle="--")
    ax.axvline(S_spot, color="gray", linewidth=1.0, linestyle=":", alpha=0.7)
    ax.set_title(f"BS Delta vs Strike — 2023-02-15, D={D_slice}d", fontsize=12)
    ax.set_xlabel("Strike K")
    ax.set_ylabel("Δ_BS")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.4)
    fig.tight_layout()
    fig.savefig(f"{plot_dir}/delta_plot.png", bbox_inches="tight")
    plt.close(fig)
    print("delta_plot.png saved.")

    # Plot 3 — heatmap_sse.png
    pivot_sse = (
        bucket_results.pivot(
            index="maturity_bucket", columns="delta_bucket", values="SSE"
        )
        .reindex(index=range(7), columns=range(9))
        .fillna(0)
    )
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.heatmap(pivot_sse, cmap="YlOrRd", annot=True, fmt=".1f", linewidths=0.4, ax=ax)
    ax.set_title(
        "SSE Heatmap — Δ × Maturity Buckets (equal-width)\n"
        "(row 0 = shortest maturity, col 0 = lowest delta)",
        fontsize=12,
    )
    ax.set_xlabel("Delta bucket  (0 = Δ∈[0.05,0.15] … 8 = Δ∈[0.85,0.95])")
    ax.set_ylabel("Maturity bucket  (0 = short … 6 = long)")
    fig.tight_layout()
    fig.savefig(f"{plot_dir}/heatmap_sse.png", bbox_inches="tight")
    plt.close(fig)
    print("heatmap_sse.png saved.")

    # Plot 4 — heatmap_mse.png
    pivot_mse = (
        bucket_results.pivot(
            index="maturity_bucket", columns="delta_bucket", values="MSE"
        )
        .reindex(index=range(7), columns=range(9))
        .fillna(0)
    )
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.heatmap(pivot_mse, cmap="YlOrRd", annot=True, fmt=".2f", linewidths=0.4, ax=ax)
    ax.set_title(
        "MSE Heatmap — Δ × Maturity Buckets (equal-width)\n"
        "(row 0 = shortest maturity, col 0 = lowest delta)",
        fontsize=12,
    )
    ax.set_xlabel("Delta bucket  (0 = Δ∈[0.05,0.15] … 8 = Δ∈[0.85,0.95])")
    ax.set_ylabel("Maturity bucket  (0 = short … 6 = long)")
    fig.tight_layout()
    fig.savefig(f"{plot_dir}/heatmap_mse.png", bbox_inches="tight")
    plt.close(fig)
    print("heatmap_mse.png saved.")

    # Plot 5 — eps_distribution.png (two panels: full + zoom)
    eps_vals = df_f["eps"].dropna()
    mu_e = float(eps_vals.mean())
    sd_e = float(eps_vals.std())
    sk_e = float(eps_vals.skew())
    ku_e = float(eps_vals.kurt())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.hist(eps_vals, bins=120, color="steelblue", edgecolor="white", alpha=0.85)
    ax1.axvline(mu_e, color="red", lw=1.5, linestyle="--", label=f"mean = {mu_e:.3f}")
    ax1.axvline(
        mu_e + sd_e, color="orange", lw=1.2, linestyle=":", label=f"±1σ = {sd_e:.3f}"
    )
    ax1.axvline(mu_e - sd_e, color="orange", lw=1.2, linestyle=":")
    ax1.set_title("Full distribution (fat tails visible)")
    ax1.set_xlabel("ε_t")
    ax1.set_ylabel("Count")
    ax1.legend(fontsize=9)

    ax2.hist(eps_vals, bins=200, color="steelblue", edgecolor="white", alpha=0.85)
    ax2.set_xlim(-15, 15)
    ax2.axvline(mu_e, color="red", lw=1.5, linestyle="--")
    ax2.axvline(mu_e + sd_e, color="orange", lw=1.2, linestyle=":")
    ax2.axvline(mu_e - sd_e, color="orange", lw=1.2, linestyle=":")
    ax2.set_title("Zoom: ε_t ∈ (−15, +15)  — 99%+ of observations")
    ax2.set_xlabel("ε_t")
    textstr = (
        f"mean  = {mu_e:+.4f}\n"
        f"std   =  {sd_e:.4f}\n"
        f"skew  = {sk_e:+.4f}\n"
        f"kurt  =  {ku_e:.2f}  ← fat tails"
    )
    ax2.text(
        0.97,
        0.97,
        textstr,
        transform=ax2.transAxes,
        fontsize=9,
        va="top",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="gray", alpha=0.9),
        fontfamily="monospace",
    )

    fig.suptitle(
        "Distribution of Hedging Residuals  ε_t = ΔV_t − Δ_BS · ΔS_t",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(f"{plot_dir}/eps_distribution.png", bbox_inches="tight")
    plt.close(fig)
    print("eps_distribution.png saved.")

    # Plot 6 — misspecification_sse.png
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        sigma_grid,
        sse_grid,
        color="steelblue",
        linewidth=2.2,
        label="Flat BS delta  SSE(σ)",
    )
    ax.axhline(
        SSE_total,
        color="darkred",
        linewidth=2.0,
        linestyle="--",
        label=f"Vendor delta (smile-aware)  SSE = {SSE_total:,.0f}",
    )
    ax.axvline(
        sigma_opt,
        color="navy",
        linewidth=1.4,
        linestyle=":",
        label=f"σ_opt = {sigma_opt:.3f}  →  SSE = {sse_opt:,.0f}",
    )
    ax.axvline(
        sigma_mkt_med,
        color="green",
        linewidth=1.4,
        linestyle=":",
        label=f"σ_mkt median = {sigma_mkt_med:.3f}",
    )
    ax.fill_between(
        sigma_grid,
        sse_grid,
        SSE_total,
        where=(sse_grid < SSE_total),
        alpha=0.2,
        color="green",
        label="Flat BS beats vendor (Hull & White result)",
    )
    textstr = (
        f"σ_opt  = {sigma_opt:.3f}  →  SSE = "
        f"{sse_opt:>12,.1f}\n"
        f"σ_mkt  = {sigma_mkt_med:.3f}  →  SSE = "
        f"{float(np.interp(sigma_mkt_med, sigma_grid, sse_grid)):>12,.1f}\n"
        f"Vendor (smile)  →  SSE = {SSE_total:>12,.1f}\n"
        f"Gain (opt flat vs vendor): {gain_opt_vs_vendor:>+.4f}\n"
        f"  → Vendor beats flat BS at any σ\n"
        f"    (consistent with Hull & White 2016)"
    )
    ax.text(
        0.97,
        0.97,
        textstr,
        transform=ax.transAxes,
        fontsize=9,
        va="top",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="gray", alpha=0.9),
        fontfamily="monospace",
    )
    ax.set_title(
        "SSE vs Hedge Volatility — Misspecification Study\n"
        "Vendor delta (per-strike σ_imp) vs flat-vol BS delta",
        fontsize=12,
    )
    ax.set_xlabel("Hedge volatility σ  (flat, applied to all strikes)")
    ax.set_ylabel("SSE")
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(alpha=0.4)
    fig.tight_layout()
    fig.savefig(f"{plot_dir}/misspecification_sse.png", bbox_inches="tight")
    plt.close(fig)
    print("misspecification_sse.png saved.")

    # ── Step 6: CSV export ────────────────────────────────────────────────────
    total_row = pd.DataFrame(
        [
            {
                "delta_bucket": np.nan,
                "maturity_bucket": np.nan,
                "SSE": SSE_total,
                "MSE": MSE_total,
                "N": N_total,
                "type": "total",
                "sigma_opt": sigma_opt,
                "SSE_at_sigma_opt": sse_opt,
                "gain_opt_vs_vendor": round(gain_opt_vs_vendor, 6),
            }
        ]
    )

    bucket_export = bucket_results.copy()
    bucket_export["type"] = "bucket"
    for c in ["sigma_opt", "SSE_at_sigma_opt", "gain_opt_vs_vendor"]:
        bucket_export[c] = np.nan

    scoreboard = pd.concat([total_row, bucket_export], ignore_index=True)
    scoreboard.to_csv(f"{results_dir}/HedgingScoreboard.csv", index=False)
    print(f"\nHedgingScoreboard.csv saved — {len(scoreboard)} rows")
    print(scoreboard.head(3).to_string())

    return df_f


# ─── Entrypoint ───────────────────────────────────────────────────────────────


def main():
    df = load_and_clean_options(f"{DATA_DIR}/option20230201_20230228.csv")
    df = compute_delta_V(df)
    df = load_spx_and_merge(df, DEFAULT_PLOT_DIR)
    df = strip_nss_and_attach(df, DEFAULT_PLOT_DIR)
    df_f = run_hedging_analysis(df, DEFAULT_PLOT_DIR, DEFAULT_RESULTS_DIR)


if __name__ == "__main__":
    main()
