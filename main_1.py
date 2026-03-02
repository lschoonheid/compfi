import os
import argparse
import numpy as np
import numpy.typing as npt
import pandas as pd
import datetime
from datetime import date as dt
import matplotlib.pyplot as plt
from tqdm import tqdm
import math

from skfolio.datasets import load_sp500_implied_vol_dataset
from statsmodels.tsa.stattools import coint
import statsmodels.formula.api as smf


# Local imports
from src.helpers import download_prices_yahoo, fetch_spx_close, fetch_vix_close, Prices


plt.style.use("seaborn-v0_8-whitegrid")

plt.rcParams.update(
    {
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "figure.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.4,
        "grid.linewidth": 0.8,
    }
)


def style_ax(ax, title="", xlabel="Date", ylabel=""):
    ax.set_title(title, fontsize=14)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend()


# Defaults
DEFAULT_TICKER = "AAPL"
DEFAULT_START_DATE = "2010-01-01"
DEFAULT_END_DATE = dt.today().strftime("%Y-%m-%d")
DEFAULT_PLOT_DIR = "plots"
DEFAULT_VRP_ESTIMATOR = "garman_klass_vol"


LN_2 = np.log(2)
SECONDS_IN_DAY = 24 * 60 * 60


# ─── Mathematical estimators ──────────────────────────────────────────────────


def log_returns(prices: Prices) -> npt.NDArray[np.float64]:
    """
    Calculate log returns from closing prices.

    $\\log{\frac{S_{t_{k+1}}}{S_{t_k}}} \\approx \\frac{S_{t_{k+1}} - S_{t_k}}{S_{t_k}}$
    """
    values: npt.NDArray[np.float64] = prices.values.flatten()
    return np.log(values[1:] / values[:-1])


def get_T(
    prices: Prices, times: None | Prices, include_non_trading_days: bool = False
) -> int:
    """Return number of days in the sample."""
    if times is None:
        return len(prices) - 1
    if include_non_trading_days:
        return ((times.iloc[-1] - times.iloc[0]) / SECONDS_IN_DAY).value / 1000000000  # type: ignore
    return len(times) - 1


def get_dt(
    times: None | Prices, include_non_trading_days: bool = False
) -> npt.NDArray[np.float64] | float:
    if times is None:
        return 1
    if include_non_trading_days:
        return np.array(
            (np.diff(np.array(times.values, dtype=np.float64))) / SECONDS_IN_DAY,
            dtype=np.float64,
        )
    return 1


def mean_drift_estimator(prices: Prices, times: Prices) -> float:
    N = len(prices)
    dts = get_dt(times)
    return np.sum(log_returns(prices) / dts) / N


def telescoping_estimator(prices: Prices, times: Prices | None = None) -> float:
    """Assumes dt = T/N"""
    T = get_T(prices, times)
    s_f = prices.values[-1][0]
    s_0 = prices.values[0][0]
    return np.log(s_f / s_0) / T


def mu_hat(prices: Prices, times: Prices | None = None) -> float:
    """Uses the telescoping estimator if times are not provided, otherwise uses the mean drift estimator."""
    if times is None:
        return telescoping_estimator(prices)
    return mean_drift_estimator(prices, times)


def unbiased_realized_volatility_estimator(
    prices: Prices, times: Prices | None = None
) -> float:
    N = len(prices)
    mu_hat_sq = mu_hat(prices, times=times) ** 2
    # Number of days in the sample
    T = get_T(prices, times)
    dts = get_dt(times)

    log_S_k_sq: npt.NDArray[np.float64] = log_returns(prices) ** 2
    return (np.sum(log_S_k_sq / dts) - T * mu_hat_sq) / (N - 1)


def garman_klass_estimator(
    high: Prices, low: Prices, open: Prices, close: Prices, times: Prices | None = None
) -> float:
    T = get_T(high, times)

    term1 = np.sum(np.log(high / low) ** 2) / (2 * T)
    term2 = ((2 * LN_2 - 1) / T) * np.sum(np.log(close / open) ** 2)
    return np.sqrt(term1 - term2)


def get_volatilities(data: pd.DataFrame) -> pd.DataFrame:
    # Extract the relevant columns
    high: Prices = data["High"].astype(float)
    low: Prices = data["Low"].astype(float)
    opening: Prices = data["Open"].astype(float)
    closing: Prices = data["Close"].astype(float)
    times = pd.Series(data.index)

    # Mean estimator
    mu_hat_N_val = mu_hat(closing, times=times)
    # Volatility estimators
    sigma_hat_sq_N = unbiased_realized_volatility_estimator(closing, times=times)
    sigma_garman_klass = garman_klass_estimator(
        high, low, opening, closing, times=times
    )
    return pd.DataFrame(
        {
            "mu_hat": mu_hat_N_val,
            "unbiased_realized_vol_sq": sigma_hat_sq_N,
            "garman_klass_vol": sigma_garman_klass,
        },
        index=[data.index[-1]],
    )


# ─── Plot functions ───────────────────────────────────────────────────────────


def plot_ticker(
    series: Prices,
    ticker: str,
    price_type: str,
    start_date: str,
    end_date: str,
    plot_dir: str,
    save=True,
) -> None:

    # Init plot
    fig, ax = plt.subplots(figsize=(12, 6))

    # Plot
    ax.plot(series, label=f"{price_type.capitalize()} Price", color="blue")
    ax.set_xlim(series.index[0], series.index[-1])
    ax.set_ylim(0, series.values.max() * 1.1)  # type: ignore
    style_ax(
        ax,
        title=f"{ticker} Historical {price_type.capitalize()} Prices",
        ylabel="Price (USD)",
    )

    if not save:
        plt.show()
        plt.close(fig)
        return

    # Make dir
    os.makedirs(plot_dir, exist_ok=True)
    # Save
    fig.savefig(
        f"{plot_dir}/{price_type.lower()}_price_{ticker}_{start_date}_{end_date}.png"
    )
    plt.close(fig)
    return


# ─── I/O and data loading ─────────────────────────────────────────────────────


def load_spx_vix_data(
    fixed_date: str = "2025-03-05",
) -> tuple[float, float, float, float, float]:
    """
    Returns S0, F0, vix_market, r, T for the given fixed date.
    """
    spx_end = pd.to_datetime(fixed_date)
    spx_start = spx_end - datetime.timedelta(days=365)

    spx_data = fetch_spx_close(spx_start, spx_end)
    lastBusDay = spx_data.index[-1]
    S0 = float(spx_data["Close"].values[-1])

    vix_data = fetch_vix_close(lastBusDay, lastBusDay + datetime.timedelta(days=30))
    vix_market = float(vix_data["Close"].values[0])

    T = 30 / 365.0
    r = 0.02
    F0 = S0 * math.exp(r * T)

    return S0, F0, vix_market, r, T


def load_options(
    puts_path: str, calls_path: str, F0: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load puts and calls CSVs, filter OTM, compute midquote, drop illiquid.
    """
    puts = pd.read_csv(puts_path)
    calls = pd.read_csv(calls_path)

    puts_otm = puts[puts["strike"] < F0].copy()
    calls_otm = calls[calls["strike"] > F0].copy()

    puts_otm["mid"] = (puts_otm["bid"] + puts_otm["ask"]) / 2
    calls_otm["mid"] = (calls_otm["bid"] + calls_otm["ask"]) / 2

    puts_otm = (
        puts_otm[puts_otm["bid"] > 0].sort_values("strike").reset_index(drop=True)
    )
    calls_otm = (
        calls_otm[calls_otm["bid"] > 0].sort_values("strike").reset_index(drop=True)
    )

    return puts_otm, calls_otm


def estimate_vix(
    puts_otm: pd.DataFrame, calls_otm: pd.DataFrame, r: float, T: float
) -> float:
    """
    Compute VIX estimate from OTM puts and calls using eq. 18.
    """
    K_p = puts_otm["strike"].values
    P = puts_otm["mid"].values
    K_c = calls_otm["strike"].values
    C = calls_otm["mid"].values

    puts_sum = float(np.sum(P[:-1] * (1.0 / K_p[:-1] - 1.0 / K_p[1:])))
    K_c_prev = np.concatenate([[K_p[-1]], K_c[:-1]])
    calls_sum = float(np.sum(C * (1.0 / K_c_prev - 1.0 / K_c)))

    VIX2_hat = (2.0 * math.exp(r * T) / T) * (puts_sum + calls_sum)
    return 100.0 * math.sqrt(VIX2_hat)


def plot_vix_vs_realized(
    realized_vs_vix: pd.DataFrame, ticker: str, plot_dir: str
) -> None:
    """
    Plot VIX (daily) against each realized volatility estimator in a 1x2 grid.
    Each panel shows one estimator vs VIX in black dashed, making comparison cleaner.
    """
    estimators = [
        ("garman_klass_vol", "Garman-Klass", "green"),
        ("unbiased_realized_vol_sq", "Unbiased", "red"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=False)

    for ax, (col, label, color) in zip(axes, estimators):
        # For unbiased we need to take sqrt since it stores variance
        if col == "unbiased_realized_vol_sq":
            series = np.sqrt(realized_vs_vix[col])
        else:
            series = realized_vs_vix[col]

        ax.plot(
            realized_vs_vix.index,
            realized_vs_vix["vix_daily"],
            label="VIX (daily)",
            color="black",
            linestyle="--",
            linewidth=0.8,
            alpha=0.8,
        )
        ax.plot(
            realized_vs_vix.index,
            series,
            label=f"{label}",
            color=color,
            alpha=0.7,
            linewidth=0.8,
        )
        style_ax(
            ax,
            title=f"{label} vs VIX",
            ylabel="Volatility (daily)",
        )

    start_date = str(realized_vs_vix.index[0].date())
    end_date = str(realized_vs_vix.index[-1].date())
    fig.suptitle(
        f"{ticker} Realized Volatility Estimators vs VIX (daily)",
        fontsize=16,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(
        f"{plot_dir}/vix_vs_realized_volatility_{ticker}_{start_date}_{end_date}.png"
    )
    plt.close(fig)
    print("VIX vs Realized Volatility plot saved.")


def plot_vix_bar(VIX_hat: float, vix_market: float, plot_dir: str, date: str) -> None:
    """Plot a bar chart comparing the estimated VIX against the market-quoted VIX."""
    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(
        ["VIX Estimated", "VIX Market"],
        [VIX_hat, vix_market],
        color=["steelblue", "darkorange"],
        width=0.4,
    )
    for bar, val in zip(bars, [VIX_hat, vix_market]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.2,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=12,
        )
    ax.set_title(f"VIX Estimated vs Market ({date})", fontsize=13)
    ax.set_ylabel("VIX")
    ax.set_ylim(0, max(VIX_hat, vix_market) * 1.2)
    ax.grid(axis="y", alpha=0.3)
    os.makedirs(plot_dir, exist_ok=True)
    fig.savefig(f"{plot_dir}/vix_estimated_vs_market.png")
    plt.close(fig)
    print("VIX plot saved.")


def plot_rolling_volatility(
    volatilities_rolling_30_df: pd.DataFrame,
    ticker: str,
    window: int,
    plot_dir: str,
) -> None:
    """
    Plot rolling volatility estimates (Garman-Klass and Unbiased) in the
    top panel, with a dedicated drift panel below.
    """
    idx = volatilities_rolling_30_df.index
    fig, (ax_vol, ax_drift) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    ax_vol.plot(
        idx,
        volatilities_rolling_30_df["garman_klass_vol"],
        color="green",
        linewidth=0.9,
        alpha=0.8,
        label="Garman-Klass",
    )
    ax_vol.plot(
        idx,
        np.sqrt(volatilities_rolling_30_df["unbiased_realized_vol_sq"]),
        color="red",
        linewidth=0.9,
        alpha=0.8,
        label="Unbiased (eq. 13)",
    )
    ax_vol.set_xlim(idx[0], idx[-1])
    style_ax(ax_vol, title="Rolling Volatility Estimates", ylabel="Volatility (daily)")

    # Drift panel
    ax_drift.plot(
        idx,
        volatilities_rolling_30_df["mu_hat"],
        color="purple",
        linewidth=0.8,
        alpha=0.8,
        label=r"$\hat{\mu}$ (drift)",
    )
    ax_drift.axhline(0, color="gray", linewidth=0.7, linestyle="--")
    ax_drift.set_xlim(idx[0], idx[-1])
    style_ax(
        ax_drift,
        title=r"Rolling Drift Estimate $\hat{\mu}$",
        ylabel="Drift (daily)",
    )

    fig.suptitle(
        f"{ticker} Rolling Volatility Estimates (window = {window}d)",
        fontsize=15,
        fontweight="bold",
    )

    start_date = str(idx[0].date())
    end_date = str(idx[-1].date())
    os.makedirs(plot_dir, exist_ok=True)
    fig.savefig(f"{plot_dir}/rolling_volatility_{ticker}_{start_date}_{end_date}.png")
    plt.close(fig)


def plot_drift_multi_window(
    data: pd.DataFrame,
    ticker: str,
    plot_dir: str,
) -> None:
    """
    Illustrate Var(μ̂_N) = σ²/T by computing the telescoping drift estimator
    at four rolling window sizes: 30d, 252d, 756d, and ~6 years.

    The 6-year window directly corresponds to the theoretical result from
    Appendix A (eq. 11): to achieve a 95% CI of ±0.5% precision on μ̂,
    one needs T ≥ (1.96 × σ / 0.005)² ≈ 6.146 years for σ = 20%.

    Telescoping estimator:  μ̂(t, w) = [log S_t - log S_{t-w}] / w  (daily)
                            annualised by multiplying by 252.

    The x-axis starts from max_start — the first date at which ALL four
    window series are simultaneously defined — so no series is clipped.

    The 30d series is plotted with low alpha to show noise structure
    without overwhelming the more informative longer-window estimates.
    """
    log_close = np.log(data["Close"].astype(float).squeeze())
    log_rets = log_close.diff().dropna()
    sigma_daily = float(log_rets.std())
    sigma_ann = sigma_daily * np.sqrt(252)

    # Full-sample telescoping μ (annualised)
    T_total = len(data) - 1
    mu_full_daily = (log_close.iloc[-1] - log_close.iloc[0]) / T_total
    mu_full_ann = float(mu_full_daily * 252)

    # Theoretical minimum window from eq. 11 (Appendix A):
    # T_years = (1.96 × σ_ann / ε_ann)²  for σ = 0.20, ε ≈ 15.8% → T ≈ 6.146 years
    # In trading days: w_theory = round(6.146 × 252)
    w_theory = int(round(6.146 * 252))  # 1549 trading days ≈ 6.146 years

    windows = [
        (30,       "30d  (1 month)",        "tab:red"),
        (252,      "252d (1 year)",          "tab:orange"),
        (w_theory, f"{w_theory}d (~6.1 yr, eq. 11)", "tab:blue"),
    ]

    # Drop windows that exceed the available history (would produce all-NaN series)
    n_obs = len(log_close)
    windows = [(w, label, color) for w, label, color in windows if w < n_obs]

    # μ̂(t, w) = (log S_t - log S_{t-w}) / w × 252  (annualised)
    drift_series: dict[int, pd.Series] = {
        w: (log_close.diff(w) / w * 252).rename(f"mu_{w}d") for w, _, _ in windows
    }

    # Start x-axis from the first date where ALL series are defined
    max_start = max(s.first_valid_index() for s in drift_series.values())
    idx = data.index
    idx_clipped = idx[idx >= max_start]

    # Visual weight: 30d is intentionally faint
    alphas = {30: 0.20, 252: 0.80, w_theory: 0.95}
    linewidths = {30: 0.5, 252: 0.9, w_theory: 1.4}

    # ── Console summary ───────────────────────────────────────────────────────
    print(f"\n--- Drift Noise Decomposition for {ticker} ---")
    print(f"Full-sample σ_daily = {sigma_daily:.5f}  |  σ_ann = {sigma_ann:.2%}")
    print(f"Full-sample μ (telescoping) = {mu_full_ann:.2%} / yr")
    print(f"Theoretical minimum window (eq. 11): {w_theory} trading days\n")
    print(f"{'Window':<30} | {'T (days)':>8} | {'σ/√T (ann)':>10} | {'95% CI ±':>10}")
    print("-" * 67)
    for w, label, _ in windows:
        theo = sigma_ann / np.sqrt(w)
        print(f"{label:<30} | {w:>8} | {theo:>9.1%} | ±{1.96 * theo:>8.1%}")

    # ── Figure ────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(1, 1, figsize=(14, 6))

    for w, label, color in windows:
        ax.plot(
            idx_clipped,
            drift_series[w].reindex(idx_clipped),
            color=color,
            linewidth=linewidths[w],
            alpha=alphas[w],
            label=label,
        )

    ax.axhline(0, color="gray", linewidth=0.7, linestyle="--")
    ax.axhline(
        mu_full_ann,
        color="black",
        linewidth=1.0,
        linestyle=":",
        label=f"Full-sample μ = {mu_full_ann:.1%} / yr",
    )

    ax.set_xlim(idx_clipped[0], idx_clipped[-1])
    style_ax(
        ax,
        title=(
            f"{ticker} — Rolling Drift Estimate μ̂ ({len(windows)} window sizes)\n"
            r"Var($\hat{\mu}_N$) = $\sigma^2$/T  —  "
            f"green (~6 yr) is the minimum window for ±0.5% precision "
            r"(Appendix A, eq. 11, $\sigma$ = 20%)"
        ),
        ylabel="μ̂ (annualised)",
    )

    fig.tight_layout()
    os.makedirs(plot_dir, exist_ok=True)
    fig.savefig(
        f"{plot_dir}/drift_window_comparison_{ticker}.png",
        bbox_inches="tight",
    )
    plt.close(fig)
    print("Drift window comparison plot saved.")


def plot_vrp(realized_vs_implied: pd.DataFrame, ticker: str, plot_dir: str) -> None:
    """Plot realized vs implied volatility and the Volatility Risk Premium (VRP)."""
    fig, (ax_impl, ax_vrp) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    ax_impl.plot(
        realized_vs_implied.index,
        realized_vs_implied["garman_klass_vol"],
        label="Realized Vol — Garman-Klass",
        color="green",
        alpha=0.7,
    )
    ax_impl.plot(
        realized_vs_implied.index,
        np.sqrt(realized_vs_implied["unbiased_realized_vol_sq"]),
        label="Realized Vol — Unbiased (eq. 13)",
        color="red",
        alpha=0.7,
    )
    ax_impl.plot(
        realized_vs_implied.index,
        realized_vs_implied["implied_vol_daily"],
        label=f"Implied Vol - {ticker} (daily)",
        alpha=0.7,
        linestyle="-",
        color="black",
    )
    style_ax(
        ax_impl,
        title=f"{ticker} Realized vs Implied Volatility (daily)",
        ylabel="Volatility (daily)",
    )
    vrp = realized_vs_implied["VRP"]
    mean_vrp = vrp.mean()
    ax_vrp.plot(
        realized_vs_implied.index,
        vrp,
        label=f"VRP - {ticker}",
        color="black",
        linewidth=0.8,
        alpha=0.9,
    )
    ax_vrp.fill_between(
        realized_vs_implied.index,
        vrp,
        0,
        where=(vrp >= 0),
        color="green",
        alpha=0.3,
        label="VRP > 0 (implied > realized)",
    )
    ax_vrp.fill_between(
        realized_vs_implied.index,
        vrp,
        0,
        where=(vrp < 0),
        color="red",
        alpha=0.3,
        label="VRP < 0 (realized > implied)",
    )
    ax_vrp.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax_vrp.axhline(
        mean_vrp,
        color="red",
        linestyle=":",
        linewidth=1.2,
        label=f"Mean VRP = {mean_vrp:.4f}",
    )
    style_ax(
        ax_vrp, title=f"{ticker} Volatility Risk Premium (VRP)", ylabel="VRP (daily)"
    )
    start_date = str(realized_vs_implied.index[0].date())
    end_date = str(realized_vs_implied.index[-1].date())
    fig.savefig(f"{plot_dir}/vrp_{ticker}_{start_date}_{end_date}.png")
    plt.close(fig)


def plot_rolling_correlation(
    realized_vs_vix: pd.DataFrame, ticker: str, window: int, plot_dir: str
) -> None:
    """Plot rolling correlation between each realized volatility estimator and VIX."""
    fig, ax = plt.subplots(figsize=(12, 5))
    all_rolling = pd.DataFrame(
        {
            "Garman-Klass": realized_vs_vix["garman_klass_vol"]
            .rolling(window)
            .corr(realized_vs_vix["vix_daily"]),
            "Unbiased": np.sqrt(realized_vs_vix["unbiased_realized_vol_sq"])
            .rolling(window)
            .corr(realized_vs_vix["vix_daily"]),
        }
    )
    linestyles = ["-", "--"]
    for col, ls in zip(all_rolling.columns, linestyles):
        ax.plot(all_rolling.index, all_rolling[col], label=col, alpha=0.7, linestyle=ls)
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    style_ax(
        ax,
        title=f"{ticker} Rolling Correlation vs VIX (window={window}d)",
        ylabel="Correlation",
    )
    fig.tight_layout()
    fig.savefig(f"{plot_dir}/rolling_correlation_vix_{ticker}.png")
    plt.close(fig)


def plot_cointegration(
    realized_vs_vix: pd.DataFrame, ticker: str, plot_dir: str
) -> None:
    """Plot normalized cointegration spreads between each realized vol estimator and VIX."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for ax, (col, label) in zip(
        axes,
        [
            ("garman_klass_vol", "Garman-Klass"),
            ("unbiased_vol", "Unbiased"),
        ],
    ):
        if col == "unbiased_vol":
            series = np.sqrt(realized_vs_vix["unbiased_realized_vol_sq"])
        else:
            series = realized_vs_vix[col]
        stat, p_value, _ = coint(series, realized_vs_vix["vix_daily"])
        spread = series - realized_vs_vix["vix_daily"]
        spread_norm = (spread - spread.mean()) / spread.std()
        ax.plot(spread_norm.index, spread_norm, linewidth=0.8, color="steelblue")
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
        ax.axhline(2, color="red", linestyle=":", linewidth=0.8)
        ax.axhline(-2, color="red", linestyle=":", linewidth=0.8)
        ax.set_title(
            f"{label} vs VIX — spread (p-value: {p_value:.4f} "
            f"{'[cointegrated]' if p_value < 0.05 else '[not cointegrated]'})"
        )
        ax.set_ylabel("Spread (normalized)")
        ax.grid()
    axes[-1].set_xlabel("Date")
    fig.suptitle(f"{ticker} Cointegration Spread vs VIX", fontsize=14)
    fig.tight_layout()
    fig.savefig(f"{plot_dir}/cointegration_spread_vix_{ticker}.png")
    plt.close(fig)


def _plot_regression_data(
    reg_data: pd.DataFrame,
    ticker: str,
    plot_dir: str,
) -> None:
    """
    Plot the three regression series (SPX log returns, VIX changes,
    realized vol changes) as stacked time-series panels.
    """
    fig, (ax_ret, ax_vix, ax_vol) = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    # --- SPX log returns (bar chart: green up, red down) ---
    returns = reg_data["spx_returns"]
    colors = ["steelblue" if r >= 0 else "tomato" for r in returns]
    ax_ret.bar(returns.index, returns, color=colors, width=1.5, alpha=0.8)
    ax_ret.axhline(0, color="black", linewidth=0.7)
    style_ax(ax_ret, title="SPX Daily Log Returns", ylabel="Log Return")

    # --- VIX daily changes ---
    vix_ch = reg_data["vix_changes"]
    ax_vix.plot(vix_ch.index, vix_ch, color="black", linewidth=0.9, label="VIX Δ")
    ax_vix.fill_between(
        vix_ch.index, vix_ch, 0, where=(vix_ch >= 0), color="red", alpha=0.25
    )
    ax_vix.fill_between(
        vix_ch.index, vix_ch, 0, where=(vix_ch < 0), color="green", alpha=0.25
    )
    ax_vix.axhline(0, color="gray", linewidth=0.7, linestyle="--")
    style_ax(ax_vix, title="VIX Daily Changes (Δ Close)", ylabel="ΔVIX")

    # --- Realized vol daily changes ---
    vol_ch = reg_data["realized_vol_lagged"]
    ax_vol.bar(
        vol_ch.index,
        vol_ch,
        color="steelblue",
        width=1.5,
        alpha=0.7,
        label="σ̂_{t-1}^{5d}",
    )
    ax_vol.axhline(0, color="gray", linewidth=0.7, linestyle="--")
    style_ax(
        ax_vol,
        title="Lagged 5-day Realized Vol (σ̂_{t-1}^{5d})",
        ylabel="σ̂_{t-1}^{5d}",
    )

    fig.suptitle(f"{ticker} SPX Regression Input Series", fontsize=14)
    fig.tight_layout()
    os.makedirs(plot_dir, exist_ok=True)
    fig.savefig(f"{plot_dir}/regression_data_{ticker}.png")
    plt.close(fig)


# ─── Private helpers ──────────────────────────────────────────────────────────


def _clear_plots(plot_dir: str) -> None:
    """Remove all PNG files from plot directory."""
    # Clear old plots before generating new ones
    if os.path.isdir(plot_dir):
        for f in os.listdir(plot_dir):
            if f.endswith(".png"):
                os.remove(os.path.join(plot_dir, f))


def _plot_price_series(
    data: pd.DataFrame, ticker: str, start_date: str, end_date: str, plot_dir: str
) -> None:
    """Plot high, low, open, close price series."""
    for price_type, series in zip(
        ["high", "low", "opening", "closing"],
        [data["High"], data["Low"], data["Open"], data["Close"]],
    ):
        plot_ticker(
            series.astype(float), ticker, price_type, start_date, end_date, plot_dir
        )


# ─── Data pipeline ────────────────────────────────────────────────────────────


def compute_rolling_volatilities(data: pd.DataFrame, window: int = 30) -> pd.DataFrame:
    """Compute rolling volatility estimates over a sliding window. Returns concatenated DataFrame."""
    volatilities_rolling_30 = [
        get_volatilities(data.iloc[i : i + window])
        for i in tqdm(
            range(len(data) - window), desc="Calculating rolling volatilities"
        )
    ]
    return pd.concat(volatilities_rolling_30)


def merge_implied_vol(volatilities_df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Merge rolling volatilities with implied vol from skfolio. Adds implied_vol_daily and VRP columns."""
    # Step 3 — realized vs implied volatility and VRP
    implied_vol = load_sp500_implied_vol_dataset()
    realized_vs_implied = pd.concat(
        [volatilities_df, implied_vol], axis=1, join="inner"
    )
    realized_vs_implied["implied_vol_daily"] = realized_vs_implied[ticker] / np.sqrt(
        252
    )
    realized_vs_implied["VRP"] = (
        realized_vs_implied["implied_vol_daily"]
        - realized_vs_implied[DEFAULT_VRP_ESTIMATOR]
    )
    return realized_vs_implied


def merge_vix(
    volatilities_df: pd.DataFrame, start_date: str, end_date: str
) -> pd.DataFrame:
    """Fetch VIX time series and merge with rolling volatilities. Adds vix_daily column."""
    # Step 4 — compare VIX time series with realized volatilities
    vix_data = fetch_vix_close(start_date, end_date)
    realized_vs_vix = pd.merge(
        volatilities_df,
        vix_data,
        left_index=True,
        right_index=True,
        how="inner",
    )
    realized_vs_vix["vix_daily"] = realized_vs_vix["Close"] / (100 * np.sqrt(252))
    return realized_vs_vix


def compute_regression_data(
    start_date: str,
    end_date: str,
    realized_vs_vix: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build regression dataset with three columns:
    - spx_returns:           daily log returns of SPX index (r_t)
    - vix_changes:           daily first difference of vix_daily (ΔVIX_t)
    - realized_vol_lagged:   5-day rolling mean of |r_s|, lagged by one
                             trading day: σ̂_{t-1}^{5d} = mean(|r_{t-5}|,...,|r_{t-1}|)

    Motivation for lagged rolling estimator:
    - Lag of 1 day: ensures the predictor is strictly predetermined
      at time t, eliminating any look-ahead bias and the quasi-
      tautological relationship that arises from regressing r_t on |r_t|.
    - Rolling window of 5 days: short enough to be reactive to recent
      volatility regimes, long enough to smooth idiosyncratic daily noise.
      This corresponds to one trading week — a standard choice in the
      short-horizon realized volatility literature (Andersen et al., 2003).
    - |r_t| as base measure: absolute log-return is the standard
      volatility proxy when intraday data is unavailable (Ding et al., 1993).

    Economic interpretation:
    - Regression 1 (SPX ~ ΔVIX): tests the contemporaneous leverage effect.
      Expected: β < 0, high R² (~0.65), since VIX is forward-looking and
      reacts instantaneously to SPX movements.
    - Regression 2 (SPX ~ σ̂_{t-1}^{5d}): tests whether lagged realized
      volatility has directional predictive power for future SPX returns.
      Expected: β ≈ 0 or small negative, low R² (~0.001-0.01), consistent
      with the semi-strong form of the Efficient Market Hypothesis
      (Fama, 1970): past volatility should not predict future returns.

    All series are aligned by date via inner merge.
    Returns a DataFrame with no NaN rows.
    """
    spx = fetch_spx_close(start_date, end_date)
    spx_returns = np.log(spx["Close"] / spx["Close"].shift(1)).rename("spx_returns")

    # 5-day rolling mean of absolute log-returns, lagged by 1 trading day.
    # .shift(1) ensures σ̂_{t-1} is used as predictor for r_t.
    # .rolling(5).mean() computes the mean over the trailing 5-day window.
    realized_vol_lagged = (
        spx_returns.abs()
        .rolling(window=5, min_periods=5)
        .mean()
        .shift(1)
        .rename("realized_vol_lagged")
    )

    vix_changes = realized_vs_vix["vix_daily"].diff().rename("vix_changes")

    reg_data = (
        spx_returns.to_frame()
        .merge(vix_changes.to_frame(), left_index=True, right_index=True, how="inner")
        .merge(
            realized_vol_lagged.to_frame(),
            left_index=True,
            right_index=True,
            how="inner",
        )
        .dropna()
    )
    return reg_data


# ─── Statistical analysis ─────────────────────────────────────────────────────


def run_regressions(reg_data: pd.DataFrame) -> None:
    """
    Run two OLS regressions and print summaries:
    1. spx_returns ~ vix_changes        (leverage effect)
    2. spx_returns ~ realized_vol_changes
    """
    print("\n--- Regression 1: SPX Returns ~ VIX Changes ---")
    model1 = smf.ols("spx_returns ~ vix_changes", data=reg_data).fit()
    print(model1.summary())

    print("\n--- Regression 2: SPX Returns ~ Lagged 5-day Realized Vol ---")
    model2 = smf.ols("spx_returns ~ realized_vol_lagged", data=reg_data).fit()
    print(model2.summary())


def plot_regressions(
    reg_data: pd.DataFrame,
    plot_dir: str,
) -> None:
    """
    Two-panel scatter plot with OLS regression lines.
    Left panel:  SPX returns vs VIX changes
    Right panel: SPX returns vs realized vol changes
    Each panel shows:
    - scatter points (alpha=0.2, size=6)
    - red OLS regression line
    - annotation box with β slope and R²
    - horizontal and vertical gray dashed lines at zero
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    for ax, xcol, xlabel in [
        (ax1, "vix_changes", r"$\Delta$VIX (daily units)"),
        (
            ax2,
            "realized_vol_lagged",
            r"$\hat{\sigma}_{t-1}^{5d}$ — Lagged 5-day Realized Vol",
        ),
    ]:
        x = reg_data[xcol].values
        y = reg_data["spx_returns"].values

        # Scatter
        ax.scatter(x, y, alpha=0.2, s=6, color="steelblue")

        # OLS line via numpy polyfit
        coeffs = np.polyfit(x, y, 1)
        x_line = np.linspace(x.min(), x.max(), 200)
        ax.plot(
            x_line,
            np.polyval(coeffs, x_line),
            color="red",
            linewidth=1.5,
            label="OLS fit",
        )

        # R²
        y_hat = np.polyval(coeffs, x)
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot

        # Annotation
        ax.annotate(
            f"β = {coeffs[0]:.5f}\nR² = {r2:.3f}",
            xy=(0.05, 0.90),
            xycoords="axes fraction",
            fontsize=11,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
        )

        # Zero lines
        ax.axhline(0, color="gray", linewidth=0.7, linestyle="--")
        ax.axvline(0, color="gray", linewidth=0.7, linestyle="--")

        # Clip x-axis to 99th percentile to prevent outlier stretching
        x_lo = np.percentile(x, 1) if x.min() < 0 else 0.0
        x_hi = np.percentile(x, 99)
        ax.set_xlim(x_lo, x_hi)

        style_ax(
            ax,
            title=f"SPX Returns vs {xlabel}",
            xlabel=xlabel,
            ylabel=r"SPX Log Return $r_t$",
        )

    fig.suptitle("SPX Return Regression Analysis", fontsize=14, fontweight="bold")
    fig.tight_layout()
    os.makedirs(plot_dir, exist_ok=True)
    fig.savefig(f"{plot_dir}/regression_spx.png")
    plt.close(fig)


def plot_correlation_heatmap(
    realized_vs_vix: pd.DataFrame,
    ticker: str,
    plot_dir: str,
) -> None:
    """
    Plot a heatmap of the correlation matrix between
    all realized vol estimators and VIX.
    """
    import seaborn as sns

    df_corr = pd.DataFrame(
        {
            "Garman-Klass": realized_vs_vix["garman_klass_vol"],
            "Unbiased": np.sqrt(realized_vs_vix["unbiased_realized_vol_sq"]),
            "VIX": realized_vs_vix["vix_daily"],
        }
    )
    corr = df_corr.corr()

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        corr,
        ax=ax,
        annot=True,
        fmt=".3f",
        cmap="RdYlGn",
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        annot_kws={"size": 12},
    )
    ax.set_title(
        f"{ticker} Correlation Matrix — Realized Vol Estimators vs VIX",
        fontsize=13,
        pad=12,
    )
    fig.tight_layout()
    os.makedirs(plot_dir, exist_ok=True)
    fig.savefig(f"{plot_dir}/correlation_heatmap_{ticker}.png")
    plt.close(fig)
    print("Correlation heatmap saved.")


def _print_annualized_volatilities(
    vols: pd.DataFrame,
    ticker: str,
) -> None:
    """
    Print a summary table of all volatility estimators
    in both daily and annualized (×sqrt(252)) units.
    """
    daily = {
        "Garman-Klass": vols["garman_klass_vol"].values[0],
        "Unbiased": np.sqrt(max(vols["unbiased_realized_vol_sq"].values[0], 0)),
    }

    print(f"\n--- Volatility Estimators for {ticker} (full sample) ---")
    print(f"{'Estimator':<15} {'Daily':>10} {'Annualized':>12}")
    print("-" * 40)
    for name, val in daily.items():
        annualized = val * np.sqrt(252)
        print(f"{name:<15} {val:>10.5f} {annualized:>11.2%}")
    print(
        f"\nDrift (mu_hat): {vols['mu_hat'].values[0]:.5f} daily "
        f"= {vols['mu_hat'].values[0] * 252:.2%} annualized"
    )


def _print_vix_results(VIX_hat: float, vix_market: float) -> None:
    """Print VIX estimation results to console."""
    print("\n--- Step 5: VIX Estimator ---")
    print(f"VIX estimated : {VIX_hat:.4f}")
    print(f"VIX market    : {vix_market:.4f}")
    print(f"Difference    : {abs(VIX_hat - vix_market):.4f}")


def _print_correlation_matrix(realized_vs_vix: pd.DataFrame) -> None:
    """Print correlation matrix between realized vol estimators and VIX."""
    df_print = realized_vs_vix[["garman_klass_vol", "vix_daily"]].copy()
    df_print["unbiased_vol"] = np.sqrt(realized_vs_vix["unbiased_realized_vol_sq"])
    print(df_print.corr())


# ─── Entrypoint ───────────────────────────────────────────────────────────────


def main(
    ticker: str = DEFAULT_TICKER,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    plot_dir: str = DEFAULT_PLOT_DIR,
) -> None:
    _clear_plots(plot_dir)

    # --- Data download ---
    data = download_prices_yahoo(ticker, start_date, end_date)
    _plot_price_series(data, ticker, start_date, end_date, plot_dir)

    # --- Point 3: Historical estimators ---
    vols_full = get_volatilities(data)
    print("Volatilities for the entire sample:\n", vols_full)
    _print_annualized_volatilities(vols_full, ticker)
    volatilities_df = compute_rolling_volatilities(data, window=30)
    realized_vs_implied = merge_implied_vol(volatilities_df, ticker)
    plot_rolling_volatility(volatilities_df, ticker, window=30, plot_dir=plot_dir)
    plot_drift_multi_window(data, ticker, plot_dir)
    plot_vrp(realized_vs_implied, ticker, plot_dir)

    # --- Point 4 + 5: VIX estimation ---
    vix_date = "2025-03-05"
    S0, F0, vix_market, r, T = load_spx_vix_data(fixed_date=vix_date)
    puts_otm, calls_otm = load_options(
        puts_path="data/Put_option_data_2025-04-03_final.csv",
        calls_path="data/Call_option_data_2025-04-03_final.csv",
        F0=F0,
    )
    VIX_hat = estimate_vix(puts_otm, calls_otm, r, T)
    _print_vix_results(VIX_hat, vix_market)
    # plot_vix_bar(VIX_hat, vix_market, plot_dir, date=vix_date)

    # --- Point 6: Realized vol vs VIX ---
    realized_vs_vix = merge_vix(volatilities_df, start_date, end_date)
    _print_correlation_matrix(realized_vs_vix)
    plot_vix_vs_realized(realized_vs_vix, ticker, plot_dir)
    plot_rolling_correlation(realized_vs_vix, ticker, window=252, plot_dir=plot_dir)
    plot_cointegration(realized_vs_vix, ticker, plot_dir)
    # plot_correlation_heatmap(realized_vs_vix, ticker, plot_dir)

    # --- Point 7: Regression analysis ---
    reg_data = compute_regression_data(start_date, end_date, realized_vs_vix)
    run_regressions(reg_data)
    _plot_regression_data(reg_data, ticker, plot_dir)
    plot_regressions(reg_data, plot_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assignment 1.1")
    parser.add_argument(
        "--ticker",
        type=str,
        help=f"Stock ticker symbol (e.g., {DEFAULT_TICKER})",
        default=DEFAULT_TICKER,
    )
    parser.add_argument(
        "--start-date",
        type=str,
        help=f"Start date in YYYY-MM-DD format (default: {DEFAULT_START_DATE})",
        default=DEFAULT_START_DATE,
    )
    parser.add_argument(
        "--end-date",
        type=str,
        help=f"End date in YYYY-MM-DD format (default: {DEFAULT_END_DATE})",
        default=DEFAULT_END_DATE,
    )
    parser.add_argument(
        "--plot-dir",
        type=str,
        help=f"Directory to save plots (default: {DEFAULT_PLOT_DIR})",
        default=DEFAULT_PLOT_DIR,
    )

    args = parser.parse_args()

    main(**vars(args))
