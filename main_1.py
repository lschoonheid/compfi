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
    ax.legend()


# Defaults
DEFAULT_TICKER = "AAPL"
DEFAULT_START_DATE = "2010-01-01"
DEFAULT_END_DATE = dt.today().strftime("%Y-%m-%d")
DEFAULT_PLOT_DIR = "plots"
DEFAULT_VRP_ESTIMATOR = "classical_vol"


LN_2 = np.log(2)
SECONDS_IN_DAY = 24 * 60 * 60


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
    # TODO: not sure to count weekends as dt =± 3 or keep dt = 1 for all days, even if no trading happens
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


def sigma(prices: Prices) -> float:
    return np.std(log_returns(prices))  # pyright: ignore[reportReturnType]


def parkinson_estimator(
    high: Prices, low: Prices, times: Prices | None = None
) -> float:
    """Normalizes by T"""
    assert len(high) == len(
        low
    ), "High and Low price series must be of the same length."
    T = get_T(high, times)
    term = np.sum(np.log(high / low) ** 2)
    return np.sqrt(term / (4 * LN_2 * T))


def garman_klass_estimator(
    high: Prices, low: Prices, open: Prices, close: Prices, times: Prices | None = None
) -> float:
    T = get_T(high, times)

    term1 = np.sum(np.log(high / low) ** 2) / (2 * T)
    term2 = ((2 * LN_2 - 1) / T) * np.sum(np.log(close / open) ** 2)
    return np.sqrt(term1 - term2)


# def calc_yang_zhang_vol(high: Prices, low: Prices, open: Prices, close: Prices) -> float:
#     n = len(high)
#     c_prev = close.shift(1)
#     s2_o = np.log(open / c_prev).var()
#     s2_c = np.log(close / open).var()
#     s2_rs = (
#         np.log(high / open) * (np.log(high / open) - np.log(close / open))
#         + np.log(low / open) * (np.log(low / open) - np.log(close / open))
#     ).mean()

#     k = 0.34 / (1.34 + (n + 1) / (n - 1))
#     return np.sqrt(s2_o + k * s2_c + (1 - k) * s2_rs)


def get_volatilities(data: pd.DataFrame) -> pd.DataFrame:
    # Extract the relevant columns
    high: Prices = data["High"].astype(float)
    low: Prices = data["Low"].astype(float)
    opening: Prices = data["Open"].astype(float)
    closing: Prices = data["Close"].astype(float)
    times = pd.Series(data.index)

    # Mean estimator
    mu_hat_N_val = mu_hat(closing, times=times)
    # Volatility estimator
    sigma_classical = sigma(closing)
    sigma_hat_sq_N = unbiased_realized_volatility_estimator(closing, times=times)
    sigma_parkinson = parkinson_estimator(high, low, times=times)
    sigma_garman_klass = garman_klass_estimator(
        high, low, opening, closing, times=times
    )
    return pd.DataFrame(
        {
            "mu_hat": mu_hat_N_val,
            "classical_vol": sigma_classical,
            "unbiased_realized_vol_sq": sigma_hat_sq_N,
            "parkinson_vol": sigma_parkinson,
            "garman_klass_vol": sigma_garman_klass,
        },
        index=[data.index[-1]],
    )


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
    """Plot VIX (daily) against all realized volatility estimates over time."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        realized_vs_vix.index,
        realized_vs_vix["vix_daily"],
        label="VIX (daily)",
        color="black",
        linestyle="--",
    )
    ax.plot(
        realized_vs_vix.index,
        realized_vs_vix["classical_vol"],
        label="Realized Vol - Classical",
        alpha=0.7,
    )
    ax.plot(
        realized_vs_vix.index,
        realized_vs_vix["parkinson_vol"],
        label="Realized Vol - Parkinson",
        alpha=0.7,
    )
    ax.plot(
        realized_vs_vix.index,
        np.sqrt(realized_vs_vix["unbiased_realized_vol_sq"]),
        label="Realized Vol - Unbiased",
        alpha=0.7,
        color="red",
    )
    ax.plot(
        realized_vs_vix.index,
        realized_vs_vix["garman_klass_vol"],
        label="Realized Vol - Garman-Klass",
        alpha=0.7,
    )
    style_ax(
        ax,
        title=f"{ticker} VIX vs Realized Volatility (daily)",
        ylabel="Volatility (daily)",
    )
    start_date = str(realized_vs_vix.index[0].date())
    end_date = str(realized_vs_vix.index[-1].date())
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
    volatilities_rolling_30_df: pd.DataFrame, ticker: str, window: int, plot_dir: str
) -> None:
    """Plot rolling volatility estimates and drift over time."""
    fig, (ax_vol, ax_drift) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    ax_vol.plot(
        volatilities_rolling_30_df.index,
        volatilities_rolling_30_df["classical_vol"],
        label="Classical Volatility",
        color="blue",
        alpha=0.5,
    )
    ax_vol.plot(
        volatilities_rolling_30_df.index,
        volatilities_rolling_30_df["parkinson_vol"],
        label="Parkinson Volatility",
        color="orange",
        alpha=0.5,
    )
    ax_vol.plot(
        volatilities_rolling_30_df.index,
        volatilities_rolling_30_df["garman_klass_vol"],
        label="Garman-Klass Volatility",
        color="green",
        alpha=0.5,
    )
    ax_vol.plot(
        volatilities_rolling_30_df.index,
        np.sqrt(volatilities_rolling_30_df["unbiased_realized_vol_sq"]),
        label="Unbiased Realized Volatility",
        color="red",
        alpha=0.5,
    )
    ax_vol.set_xlim(
        volatilities_rolling_30_df.index[0], volatilities_rolling_30_df.index[-1]
    )
    style_ax(
        ax_vol,
        title=f"{ticker} Rolling Volatility Estimates (Window = {window} days)",
        ylabel="Volatility (daily)",
    )
    ax_drift.plot(
        volatilities_rolling_30_df.index,
        volatilities_rolling_30_df["mu_hat"],
        label="Drift Estimate (mu_hat)",
        color="purple",
        alpha=0.5,
    )
    ax_drift.set_xlim(
        volatilities_rolling_30_df.index[0], volatilities_rolling_30_df.index[-1]
    )
    style_ax(
        ax_drift,
        title=f"{ticker} Rolling Drift Estimates (Window = {window} days)",
        ylabel="Drift (daily)",
    )
    start_date = str(volatilities_rolling_30_df.index[0].date())
    end_date = str(volatilities_rolling_30_df.index[-1].date())
    fig.savefig(f"{plot_dir}/rolling_volatility_{ticker}_{start_date}_{end_date}.png")
    plt.close(fig)


def plot_vrp(realized_vs_implied: pd.DataFrame, ticker: str, plot_dir: str) -> None:
    """Plot realized vs implied volatility and the Volatility Risk Premium (VRP)."""
    fig, (ax_impl, ax_vrp) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    ax_impl.plot(
        realized_vs_implied.index,
        realized_vs_implied["classical_vol"],
        label="Realized Vol - Classical",
        alpha=0.7,
    )
    ax_impl.plot(
        realized_vs_implied.index,
        realized_vs_implied["parkinson_vol"],
        label="Realized Vol - Parkinson",
        alpha=0.7,
    )
    ax_impl.plot(
        realized_vs_implied.index,
        np.sqrt(realized_vs_implied["unbiased_realized_vol_sq"]),
        label="Realized Vol - Unbiased",
        alpha=0.7,
        color="red",
    )
    ax_impl.plot(
        realized_vs_implied.index,
        realized_vs_implied["garman_klass_vol"],
        label="Realized Vol - Garman-Klass",
        alpha=0.7,
    )
    ax_impl.plot(
        realized_vs_implied.index,
        realized_vs_implied["implied_vol_daily"],
        label=f"Implied Vol - {ticker} (daily)",
        alpha=0.9,
        linestyle="--",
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
            "Classical": realized_vs_vix["classical_vol"]
            .rolling(window)
            .corr(realized_vs_vix["vix_daily"]),
            "Parkinson": realized_vs_vix["parkinson_vol"]
            .rolling(window)
            .corr(realized_vs_vix["vix_daily"]),
            "Garman-Klass": realized_vs_vix["garman_klass_vol"]
            .rolling(window)
            .corr(realized_vs_vix["vix_daily"]),
            "Unbiased": np.sqrt(realized_vs_vix["unbiased_realized_vol_sq"])
            .rolling(window)
            .corr(realized_vs_vix["vix_daily"]),
        }
    )
    linestyles = ["-", "--", "-.", ":"]
    for col, ls in zip(all_rolling.columns, linestyles):
        ax.plot(all_rolling.index, all_rolling[col], label=col, alpha=0.7, linestyle=ls)
    global_mean = all_rolling.mean(axis=1)
    # ax.plot(global_mean.index, global_mean, color="black", linewidth=1.8, linestyle="-",label=f"Global Mean = {global_mean.mean():.2f}")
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
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for ax, (col, label) in zip(
        axes,
        [
            ("classical_vol", "Classical"),
            ("parkinson_vol", "Parkinson"),
            ("garman_klass_vol", "Garman-Klass"),
        ],
    ):
        stat, p_value, _ = coint(realized_vs_vix[col], realized_vs_vix["vix_daily"])
        spread = realized_vs_vix[col] - realized_vs_vix["vix_daily"]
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


def _print_vix_results(VIX_hat: float, vix_market: float) -> None:
    """Print VIX estimation results to console."""
    print("\n--- Step 5: VIX Estimator ---")
    print(f"VIX estimated : {VIX_hat:.4f}")
    print(f"VIX market    : {vix_market:.4f}")
    print(f"Difference    : {abs(VIX_hat - vix_market):.4f}")


def _print_correlation_matrix(realized_vs_vix: pd.DataFrame) -> None:
    """Print correlation matrix between realized vol estimators and VIX."""
    corr_matrix = realized_vs_vix[
        ["classical_vol", "parkinson_vol", "garman_klass_vol", "vix_daily"]
    ].corr()
    print(corr_matrix)


def main(
    ticker: str = DEFAULT_TICKER,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    plot_dir: str = DEFAULT_PLOT_DIR,
) -> None:
    _clear_plots(plot_dir)

    data = download_prices_yahoo(ticker, start_date, end_date)
    _plot_price_series(data, ticker, start_date, end_date, plot_dir)

    print("Volatilities for the entire sample:\n", get_volatilities(data))
    volatilities_df = compute_rolling_volatilities(data, window=30)
    realized_vs_implied = merge_implied_vol(volatilities_df, ticker)
    realized_vs_vix = merge_vix(volatilities_df, start_date, end_date)

    vix_date = "2025-03-05"
    S0, F0, vix_market, r, T = load_spx_vix_data(fixed_date=vix_date)
    puts_otm, calls_otm = load_options(
        puts_path="data/Put_option_data_2025-04-03_final.csv",
        calls_path="data/Call_option_data_2025-04-03_final.csv",
        F0=F0,
    )
    VIX_hat = estimate_vix(puts_otm, calls_otm, r, T)
    _print_vix_results(VIX_hat, vix_market)
    _print_correlation_matrix(realized_vs_vix)

    plot_rolling_volatility(volatilities_df, ticker, window=30, plot_dir=plot_dir)
    plot_vrp(realized_vs_implied, ticker, plot_dir)
    plot_vix_bar(VIX_hat, vix_market, plot_dir, date=vix_date)
    plot_vix_vs_realized(realized_vs_vix, ticker, plot_dir)
    plot_rolling_correlation(realized_vs_vix, ticker, window=252, plot_dir=plot_dir)
    plot_cointegration(realized_vs_vix, ticker, plot_dir)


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
