# Julia Rotko (13603655), Matteo Postiferi (16390288), Laszlo Schoonheid (11642610)
import argparse
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt
from scipy.stats import t
from scipy.stats import f
import os
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.colors as mcolors
from scipy.ndimage import gaussian_filter


output_dir = "results/Part2"
os.makedirs(output_dir, exist_ok=True)


def simulate_hedging(
    S0, r, sigma, T, N, K, sigma_delta, hedge_freq=1, num_paths=1, seed=None
):
    if seed is not None:
        np.random.seed(seed)
    else:
        np.random.seed(42)

    dt = T / N
    timesteps = np.linspace(0, T, N + 1)

    # For all paths
    all_shares = []
    all_cash = []
    all_portfolio = []
    final_hedging_errors = []
    all_hedging_errors = []

    for _ in range(num_paths):
        S = np.zeros(len(timesteps))
        S[0] = S0

        shares = np.zeros(len(timesteps))
        cash = np.zeros(len(timesteps))
        portfolio = np.zeros(len(timesteps))
        hedging_errors = np.zeros(len(timesteps))

        # Initial option price and delta
        if T != 0:
            d1 = (np.log(S0 / K) + (r + 1 / 2 * sigma_delta**2) * T) / (
                sigma_delta * np.sqrt(T)
            )
            d2 = d1 - sigma_delta * np.sqrt(T)

            C = np.zeros(len(timesteps))
            C[0] = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

            delta0 = norm.cdf(d1)
            shares[0] = delta0
            cash[0] = C[0] - delta0 * S0
            portfolio[0] = shares[0] * S[0] + cash[0]
            hedging_errors[0] = portfolio[0] - C[0]

        for t in range(1, len(timesteps)):
            Z = np.random.normal(0, 1)
            S[t] = (
                S[t - 1] + r * S[t - 1] * dt + sigma * S[t - 1] * np.sqrt(dt) * Z
            )  # stock price

            tau = T - timesteps[t]
            if tau > 0:
                d1 = (np.log(S[t] / K) + (r + 1 / 2 * sigma_delta**2) * tau) / (
                    sigma_delta * np.sqrt(tau)
                )
                d2 = d1 - sigma_delta * np.sqrt(tau)
                delta = norm.cdf(d1)
                C[t] = S[t] * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2)
            else:
                delta = 1.0 if S[t] > K else 0.0
                C[t] = max(S[t] - K, 0)

            if t % hedge_freq == 0:  # hedge at this timestep
                delta_shares = delta - shares[t - 1]
                cash[t] = cash[t - 1] * (1 + r * dt) - delta_shares * S[t]
                shares[t] = shares[t - 1] + delta_shares
            else:
                shares[t] = shares[t - 1]
                cash[t] = cash[t - 1] * (1 + r * dt)

            portfolio[t] = shares[t] * S[t] + cash[t]
            hedging_errors[t] = portfolio[t] - C[t]

        option_payoff = max(S[-1] - K, 0)
        final_hedging_error = portfolio[-1] - option_payoff

        all_shares.append(shares)
        all_cash.append(cash)
        all_portfolio.append(portfolio)
        all_hedging_errors.append(hedging_errors)
        final_hedging_errors.append(final_hedging_error)

    return (
        timesteps,
        all_shares,
        all_cash,
        all_portfolio,
        all_hedging_errors,
        final_hedging_errors,
    )


def hypothesis_test1(
    sample1, sample2, label1="Sample 1", label2="Sample 2", alpha=0.05
):
    """
    Two-tailed F-test for equality of variances.

    H0: var(sample1) = var(sample2)
    H1: var(sample1) != var(sample2)
    """

    x1 = np.array(sample1)
    x2 = np.array(sample2)

    n1, n2 = len(x1), len(x2)
    var1 = np.var(x1, ddof=1)
    var2 = np.var(x2, ddof=1)

    F_stat = var1 / var2
    df1 = n1 - 1
    df2 = n2 - 1

    # Two-tailed p-value
    p_left = f.cdf(F_stat, df1, df2)
    p_right = 1 - p_left
    p_value = 2 * min(p_left, p_right)

    print(f"Variance {label1}: {var1:.6f}")
    print(f"Variance {label2}: {var2:.6f}")
    print(f"F-statistic: {F_stat:.6f}")
    print(f"P-value: {p_value:.6f}")
    print(f"Degrees of freedom: ({df1}, {df2})")

    if p_value < alpha:
        print("Reject H0: Variances are significantly different.")
    else:
        print("Fail to reject H0.")

    return var1, var2, F_stat, p_value


def plot_hedging_error(timesteps, all_errors_time, ax=None, title="", ylim=None):
    """
    Plots hedging errors over time for multiple paths, show mean and variability

    Hedging error should center around 0 for both scenarios, but daily hedging should have smaller variability compared to weekly hedging.
    """

    all_errors_time = np.array(all_errors_time)
    mean_error = all_errors_time.mean(axis=0)
    std_error = all_errors_time.std(axis=0)

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(timesteps, all_errors_time.T, color="blue", alpha=0.2, linewidth=0.2)
    ax.plot(
        timesteps, mean_error, color="blue", linewidth=2, label="Mean Hedging Error"
    )
    ax.fill_between(
        timesteps,
        mean_error - std_error,
        mean_error + std_error,
        color="darkblue",
        alpha=0.20,
        label="±1 Std Dev",
    )

    ax.axhline(0, color="black", linestyle="--", linewidth=0.5)
    ax.set_xlabel("Time (Years)")
    ax.set_ylabel("Hedging Error")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()

    if ylim is not None:
        ax.set_ylim(ylim)

    return ax


def plot_final_hedging_error(list_of_error_sets, labels, bins=40):
    """
    Plot final hedging error distributions for multiple scenarios on histograms
    to visualize variance.
    """

    n = len(list_of_error_sets)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 5), sharey=True)

    if n == 1:
        axes = [axes]

    for i in range(n):
        errors = np.array(list_of_error_sets[i])
        mean = np.mean(errors)
        var = np.var(errors, ddof=1)
        std = np.sqrt(var)

        # Histogram
        axes[i].hist(
            errors, bins=bins, density=True, alpha=0.3, color="blue", edgecolor="black"
        )

        axes[i].axvline(mean, linestyle="--", linewidth=2, label="Mean", color="blue")

        axes[i].axvline(
            mean + std, linestyle=":", linewidth=2, label="+1 Std", color="black"
        )
        axes[i].axvline(
            mean - std, linestyle=":", linewidth=2, label="-1 Std", color="black"
        )

        axes[i].set_title(f"{labels[i]}\nVariance = {var:.6f} | Std = {std:.6f}")
        axes[i].set_xlabel("Final Hedging Error")
        axes[i].grid(alpha=0.3)
        axes[i].legend()

    axes[0].set_ylabel("Density")

    plt.tight_layout()
    plt.legend()
    return fig


def compute_mismatched_volatility_stats(
    S0, r, T, N, K, sigma_S_list, sigma_delta_list, hedge_freq=1, num_paths=100, seed=42
):
    """Compute mean and variance of final hedging errors for all (sigma_S, sigma_delta) combinations."""

    mean_errors = np.zeros((len(sigma_S_list), len(sigma_delta_list)))
    var_errors = np.zeros((len(sigma_S_list), len(sigma_delta_list)))

    for i, sigma_S in enumerate(sigma_S_list):
        for j, sigma_delta in enumerate(sigma_delta_list):
            _, _, _, _, _, final_errors = simulate_hedging(
                S0=S0,
                r=r,
                sigma=sigma_S,
                T=T,
                N=N,
                K=K,
                sigma_delta=sigma_delta,
                hedge_freq=hedge_freq,
                num_paths=num_paths,
                seed=seed,
            )
            final_errors = np.array(final_errors)
            mean_errors[i, j] = final_errors.mean()
            var_errors[i, j] = final_errors.var()

    return mean_errors, var_errors


def plot_mismatched_volatility(
    sigma_S_list, sigma_delta_list, mean_errors, var_errors, title=""
):
    """Visualize mismatched volatility impact: 3D surfaces and heatmaps."""

    pink_blue = plt.cm.RdBu_r  # pyright: ignore[reportAttributeAccessIssue]

    Sigma_S, Sigma_delta = np.meshgrid(sigma_S_list, sigma_delta_list, indexing="ij")
    var_smooth = gaussian_filter(var_errors, sigma=0.5)

    # Figure 1: 3D surface + heatmap
    fig = plt.figure(figsize=(18, 7))
    fig.patch.set_facecolor("white")
    fig.suptitle(title, color="black", fontsize=16, y=0.95)

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.4, 1])
    ax2 = fig.add_subplot(gs[1])
    ax1.set_facecolor("white")

    ax1.set_xticks(np.linspace(sigma_S_list[0], sigma_S_list[-1], 5))
    ax1.set_yticks(np.linspace(sigma_delta_list[0], sigma_delta_list[-1], 5))

    surf1 = ax1.plot_surface(
        Sigma_S,
        Sigma_delta,
        var_smooth,
        cmap=pink_blue,
        alpha=0.82,
        edgecolor="none",
        rstride=1,
        cstride=1,
    )

    ax1.contourf(
        Sigma_S,
        Sigma_delta,
        var_smooth,
        zdir="z",
        offset=var_smooth.min(),
        cmap=pink_blue,
        alpha=0.2,
        levels=10,
    )

    ax1.zaxis.set_ticks(np.linspace(var_smooth.min(), var_smooth.max(), 6))
    ax1.set_xlabel("Stock Volatility σ_S", color="black", labelpad=8)
    ax1.set_ylabel("Delta Volatility σ_δ", color="black", labelpad=8)
    ax1.set_zlabel("Variance of Hedging Error", color="black", labelpad=8)
    ax1.set_title("Variance Surface\nσ_S vs σ_δ", color="black", fontsize=13, pad=12)
    ax1.tick_params(colors="black")
    ax1.xaxis.pane.fill = False  # pyright: ignore[reportAttributeAccessIssue]
    ax1.yaxis.pane.fill = False  # pyright: ignore[reportAttributeAccessIssue]
    ax1.zaxis.pane.fill = False  # pyright: ignore[reportAttributeAccessIssue]
    ax1.xaxis.pane.set_edgecolor(
        "#dddddd"
    )  # pyright: ignore[reportAttributeAccessIssue]
    ax1.yaxis.pane.set_edgecolor(
        "#dddddd"
    )  # pyright: ignore[reportAttributeAccessIssue]
    ax1.zaxis.pane.set_edgecolor("#dddddd")
    ax1.grid(True, color="#dddddd", linewidth=0.4)

    cb1 = fig.colorbar(surf1, ax=ax1, shrink=0.45, aspect=12, pad=0.1)
    cb1.ax.yaxis.set_tick_params(color="black")
    plt.setp(cb1.ax.yaxis.get_ticklabels(), color="black")

    # --- Heatmap ---
    ax2.set_facecolor("white")

    im = ax2.imshow(
        var_smooth,
        origin="lower",
        aspect="auto",
        extent=[
            sigma_delta_list[0],
            sigma_delta_list[-1],
            sigma_S_list[0],
            sigma_S_list[-1],
        ],  # pyright: ignore[reportArgumentType]
        cmap=pink_blue,
        interpolation="bilinear",
    )

    ax2.contour(
        np.linspace(
            sigma_delta_list[0],
            sigma_delta_list[-1],
            var_smooth.shape[1],  # pyright: ignore[reportGeneralTypeIssues]
        ),
        np.linspace(sigma_S_list[0], sigma_S_list[-1], var_smooth.shape[0]),
        var_smooth,
        levels=8,
        colors="black",
        alpha=0.25,
        linewidths=0.7,
    )

    ax2.set_xlabel("Delta Volatility σ_δ", color="black")
    ax2.set_ylabel("Stock Volatility σ_S", color="black")
    ax2.set_title("Heatmap of Hedging Error Variance", color="black", fontsize=13)
    ax2.tick_params(colors="black")
    for spine in ax2.spines.values():
        spine.set_edgecolor("#dddddd")

    cb2 = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cb2.ax.yaxis.set_tick_params(color="black")
    plt.setp(cb2.ax.yaxis.get_ticklabels(), color="black")

    plt.tight_layout(pad=3.0)
    plt.show()

    # Figure 2: Mismatch line plot
    mismatches = Sigma_delta - Sigma_S
    unique_mismatch = np.unique(mismatches)
    avg_var = np.array(
        [var_errors[np.isclose(mismatches, m)].mean() for m in unique_mismatch]
    )

    fig2, ax3 = plt.subplots(figsize=(9, 5))
    fig2.patch.set_facecolor("white")
    fig2.suptitle(title, color="black", fontsize=16, y=0.95)
    ax3.set_facecolor("white")

    sc = ax3.scatter(
        unique_mismatch, avg_var, c=avg_var, cmap=pink_blue, s=55, zorder=3
    )
    ax3.plot(
        unique_mismatch, avg_var, color="#4f8ff6", linewidth=1.8, alpha=0.6, zorder=2
    )

    ax3.axvline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.4)

    ax3.set_xlabel("Volatility Mismatch  (σ_δ − σ_S)", color="black")
    ax3.set_ylabel("Avg Variance of Final Hedging Error", color="black")
    ax3.set_title(
        "Effect of Volatility Mismatch on Hedging Performance",
        color="black",
        fontsize=13,
    )
    ax3.tick_params(colors="black")
    ax3.grid(True, color="#dddddd", linewidth=0.5)
    for spine in ax3.spines.values():
        spine.set_edgecolor("#dddddd")

    cb3 = fig2.colorbar(sc, ax=ax3, pad=0.02)
    cb3.ax.yaxis.set_tick_params(color="black")
    plt.setp(cb3.ax.yaxis.get_ticklabels(), color="black")

    plt.tight_layout()
    plt.show()

    return fig, fig2


def plot_cumulative_PnL(T, N, dt, r, S0, sigma_imp):
    np.random.seed(42)
    t = np.arange(N) * dt
    time_axis = np.linspace(0, T, N)

    fig, ax = plt.subplots(figsize=(13, 7))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    cases_above = [
        (sigma_imp * 1.2, "#4a9eff", 0.45, 0.9),
        (sigma_imp * 1.4, "#4a9eff", 0.60, 0.9),
        (sigma_imp * 1.6, "#4a9eff", 0.75, 0.9),
        (sigma_imp * 1.8, "#7fb8ff", 0.90, 1.1),
        (sigma_imp * 2.0, "#aad4ff", 1.00, 1.3),
    ]
    cases_below = [
        (sigma_imp * 0.85, "#c8956b", 0.45, 0.9),
        (sigma_imp * 0.70, "#c8956b", 0.60, 0.9),
        (sigma_imp * 0.55, "#b87d50", 0.75, 0.9),
        (sigma_imp * 0.40, "#a0673a", 0.90, 1.1),
        (sigma_imp * 0.25, "#8f5530", 1.00, 1.3),
    ]

    def compute_pnl(sr):
        Z = np.random.normal(size=N)
        S = np.zeros(N + 1)
        S[0] = S0
        for i in range(N):
            S[i + 1] = S[i] * np.exp((r - 0.5 * sr**2) * dt + sr * np.sqrt(dt) * Z[i])
        tau = np.maximum(T - t, 1e-6)
        d1 = (np.log(S[:-1] / S0) + (r + 0.5 * sigma_imp**2) * tau) / (
            sigma_imp * np.sqrt(tau)
        )
        gamma = norm.pdf(d1) / (S[:-1] * sigma_imp * np.sqrt(tau))
        contrib = (
            0.5 * gamma * S[:-1] ** 2 * (sr**2 - sigma_imp**2) * dt * np.exp(-r * t)
        )
        return np.cumsum(contrib)

    for i, (sr, color, alpha, lw) in enumerate(cases_above):
        pnl = compute_pnl(sr)
        label = (
            f"$\\sigma_{{real}}$ = {sr:.2f} > $\\sigma_{{imp}}$"
            if i == len(cases_above) - 1
            else None
        )
        ax.plot(time_axis, pnl, color=color, alpha=alpha, linewidth=lw, label=label)

    for i, (sr, color, alpha, lw) in enumerate(cases_below):
        pnl = compute_pnl(sr)
        label = (
            f"$\\sigma_{{real}}$ = {sr:.2f} < $\\sigma_{{imp}}$"
            if i == len(cases_below) - 1
            else None
        )
        ax.plot(time_axis, pnl, color=color, alpha=alpha, linewidth=lw, label=label)

    np.random.seed(42)
    pnl_eq = compute_pnl(sigma_imp)
    ax.plot(
        time_axis,
        pnl_eq,
        color="#ff4444",
        linewidth=2.8,
        label=f"$\\sigma_{{real}} = \\sigma_{{imp}}$ = {sigma_imp:.2f}",
        zorder=5,
    )

    ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.4)

    ax.set_title(
        "Delta-Hedged Portfolio — Volatility Mismatch P&L",
        color="black",
        fontsize=15,
        fontweight="normal",
        pad=18,
        fontfamily="serif",
    )
    ax.set_xlabel("Time (years)", color="#444444", fontsize=11)
    ax.set_ylabel("Discounted Cumulative P&L", color="#444444", fontsize=11)
    ax.tick_params(colors="#444444")
    for spine in ax.spines.values():
        spine.set_edgecolor("#cccccc")

    ax.legend(
        facecolor="white",
        edgecolor="#cccccc",
        labelcolor="black",
        fontsize=9.5,
        loc="upper left",
    )
    ax.grid(True, color="#eeeeee", linewidth=0.5, linestyle="-")

    plt.tight_layout()
    plt.show()
    return fig


def main():

    # Hedging simulation
    S0 = 100
    K = 99
    r = 0.06
    sigma = 0.2
    T = 1
    N = 252  # * 60 * 60 # stock evolves every minute
    num_paths = 100

    # Q1: Matched volatility
    # Hypothesis test: hedging error for daily vs. weekly hedging
    # Simulate daily hedging
    timesteps, _, _, _, all_errors_daily, final_errors_daily = simulate_hedging(
        S0,
        r,
        sigma,
        T,
        N,
        K,
        sigma_delta=sigma,
        hedge_freq=1,
        num_paths=num_paths,
        seed=10,
    )

    # Simulate weekly hedging
    _, _, _, _, all_errors_weekly, final_errors_weekly = simulate_hedging(
        S0,
        r,
        sigma,
        T,
        N,
        K,
        sigma_delta=sigma,
        hedge_freq=5,
        num_paths=num_paths,
        seed=10,
    )

    # Hypothesis test: Compare variances
    print("Hypothesis Test: Daily vs Weekly Hedging Error")
    hypothesis_test1(
        final_errors_daily,
        final_errors_weekly,
        label1="Daily Hedging",
        label2="Weekly Hedging",
    )

    # Hedging error trajectories over time
    all_errors_daily = np.array(all_errors_daily)
    all_errors_weekly = np.array(all_errors_weekly)

    global_min = min(all_errors_daily.min(), all_errors_weekly.min())
    global_max = max(all_errors_daily.max(), all_errors_weekly.max())

    shared_ylim = (global_min, global_max)

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))

    plot_hedging_error(
        timesteps,
        all_errors_daily,
        ax=axes[0],
        title="Daily Hedging Error Over Time",
        ylim=shared_ylim,
    )
    plot_hedging_error(
        timesteps,
        all_errors_weekly,
        ax=axes[1],
        title="Weekly Hedging Error Over Time",
        ylim=shared_ylim,
    )

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "hedging_error_trajectories.png"), dpi=300)
    plt.show()

    # Histograms of final hedging errors
    fig2 = plot_final_hedging_error(
        [final_errors_daily, final_errors_weekly], ["Daily Hedging", "Weekly Hedging"]
    )

    fig2.savefig(
        os.path.join(output_dir, "final_hedging_error_histograms.png"), dpi=300
    )
    plt.show()

    # Q2: Mismatched volatility
    # Daily hedging

    sigma_S_list = np.linspace(0.1, 0.8, 10)
    sigma_delta_list = np.linspace(0.1, 0.8, 10)

    mean_errors, var_errors = compute_mismatched_volatility_stats(
        S0,
        r,
        T,
        N,
        K,
        sigma_S_list,
        sigma_delta_list,
        hedge_freq=1,
        num_paths=num_paths,
        seed=42,
    )

    print(f"Mean Errors for Daily Hedging with Mismatched Volatility:{mean_errors}")

    fig3, fig4 = plot_mismatched_volatility(
        sigma_S_list,
        sigma_delta_list,
        mean_errors,
        var_errors,
        title="Daily Hedging: Impact of Volatility Mismatch",
    )
    fig3.savefig(
        os.path.join(output_dir, "mismatched_volatility_analysis.png"), dpi=300
    )
    fig4.savefig(os.path.join(output_dir, "volatility_mismatch_lineplot.png"), dpi=300)

    # Weekly hedging
    mean_errors_weekly, var_errors_weekly = compute_mismatched_volatility_stats(
        S0,
        r,
        T,
        N,
        K,
        sigma_S_list,
        sigma_delta_list,
        hedge_freq=5,
        num_paths=num_paths,
        seed=42,
    )

    fig5, fig6 = plot_mismatched_volatility(
        sigma_S_list,
        sigma_delta_list,
        mean_errors_weekly,
        var_errors_weekly,
        title="Weekly Hedging: Impact of Volatility Mismatch",
    )
    fig5.savefig(
        os.path.join(output_dir, "mismatched_volatility_analysis_weekly.png"), dpi=300
    )
    fig6.savefig(
        os.path.join(output_dir, "volatility_mismatch_lineplot_weekly.png"), dpi=300
    )

    # Q3: Cumulative PnL
    T = 1
    N = 252
    dt = T / N
    r = 0.05
    S0 = 100
    sigma_imp = 0.2
    sigma_real = 0.25

    fig7 = plot_cumulative_PnL(T, N, dt, r, S0, sigma_imp)
    fig7.savefig(os.path.join(output_dir, "cumulative_pnl.png"), dpi=300)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assignment 1.2")
    # parser.add_argument("--name", type=str, help="Your name")
    args = parser.parse_args()
    main()
