import argparse
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt
from scipy.stats import t
from scipy.stats import f
import os

output_dir = "results"
os.makedirs(output_dir, exist_ok=True)

def simulate_hedging(S0, r, sigma, T, N, K, hedge_freq=1, num_paths=1, seed=None):
    if seed is not None:
        np.random.seed(seed)
    else:
        np.random.seed(42)

    dt = T/N
    timesteps = np.linspace(0, T, N+1)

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
            d1 = (np.log(S0/K)+(r+1/2*sigma**2)*T) / (sigma * np.sqrt(T))
            d2 = d1 - sigma*np.sqrt(T)

            C = np.zeros(len(timesteps))
            C[0] = S0*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)

            delta0 = norm.cdf(d1)
            shares[0] = delta0
            cash[0] = C[0] - delta0 * S0
            portfolio[0] = shares[0]*S[0] + cash[0]
            hedging_errors[0] = portfolio[0] - C[0]

        for t in range(1, len(timesteps)):
            Z = np.random.normal(0,1)
            S[t] = S[t-1] + r * S[t-1] * dt + sigma * S[t-1] * np.sqrt(dt) * Z # stock price 

            tau = T - timesteps[t]
            if tau > 0: 
                d1 = (np.log(S[t]/K)+(r+1/2*sigma**2)*tau) / (sigma * np.sqrt(tau))
                d2 = d1 - sigma*np.sqrt(tau)
                delta = norm.cdf(d1)
                C[t] = S[t]*norm.cdf(d1) - K*np.exp(-r*tau)*norm.cdf(d2)
            else:
                delta = 1.0 if S[t] > K else 0.0
                C[t] = max(S[t]-K, 0)

            if t % hedge_freq == 0: # hedge at this timestep
                delta_shares = delta - shares[t-1]  
                cash[t] = cash[t-1]*(1+r*dt) - delta_shares * S[t]  
                shares[t] = shares[t-1] + delta_shares
            else: 
                shares[t] = shares[t-1]
                cash[t] = cash[t-1]*(1+r*dt)
            
            portfolio[t] = shares[t]*S[t] + cash[t]
            hedging_errors[t] = portfolio[t] - C[t]
        
        option_payoff = max(S[-1]-K, 0)
        final_hedging_error = portfolio[-1] - option_payoff

        all_shares.append(shares)
        all_cash.append(cash)
        all_portfolio.append(portfolio)
        all_hedging_errors.append(hedging_errors)
        final_hedging_errors.append(final_hedging_error)
    
    return timesteps, all_shares, all_cash, all_portfolio, all_hedging_errors, final_hedging_errors

def hypothesis_test1(sample1, sample2, label1="Sample 1", label2="Sample 2", alpha=0.05):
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

    
def plot_hedging_error(timesteps, all_errors_time, ax=None, title='', ylim=None):
    """
    Plots hedging errors over time for multiple paths, show mean and variability

    Hedging error should center around 0 for both scenarios, but daily hedging should have smaller variability compared to weekly hedging.
    """

    all_errors_time = np.array(all_errors_time)
    mean_error = all_errors_time.mean(axis=0)
    std_error = all_errors_time.std(axis=0)

    if ax is None:
        fig, ax = plt.subplots(figsize=(10,6))

    ax.plot(timesteps, all_errors_time.T, color='blue', alpha=0.2, linewidth=0.2)
    ax.plot(timesteps, mean_error, color='blue', linewidth=2, label='Mean Hedging Error')
    ax.fill_between(timesteps, mean_error - std_error, mean_error + std_error, color='darkblue', alpha=0.20, label='±1 Std Dev')

    ax.axhline(0, color='black', linestyle='--', linewidth=0.5)  
    ax.set_xlabel('Time (Years)')
    ax.set_ylabel('Hedging Error')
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
    fig, axes = plt.subplots(1, n, figsize=(7*n, 5), sharey=True)

    if n == 1:
        axes = [axes]

    for i in range(n):
        errors = np.array(list_of_error_sets[i])
        mean = np.mean(errors)
        var = np.var(errors, ddof=1)
        std = np.sqrt(var)

        # Histogram
        axes[i].hist(errors, bins=bins, density=True,
                     alpha=0.3, color='blue', edgecolor='black')
        
        axes[i].axvline(mean, linestyle='--', linewidth=2, label='Mean', color='blue')

        axes[i].axvline(mean + std, linestyle=':', linewidth=2, label='+1 Std', color='black')
        axes[i].axvline(mean - std, linestyle=':', linewidth=2, label='-1 Std', color='black')

        axes[i].set_title(
            f"{labels[i]}\nVariance = {var:.6f} | Std = {std:.6f}"
        )
        axes[i].set_xlabel("Final Hedging Error")
        axes[i].grid(alpha=0.3)
        axes[i].legend()

    axes[0].set_ylabel("Density")

    plt.tight_layout()
    plt.legend()
    return fig

def main():

    # Hedging simulation
    S0 = 100
    K = 99
    r = 0.06
    sigma = 0.2
    T = 1
    N = 252 # * 60 * 60 # stock evolves every minute
    num_paths = 500

    # Q1. Hypothesis test: hedging error for daily vs. weekly hedging
    # Simulate daily hedging
    timesteps, _, _, _, all_errors_daily, final_errors_daily = simulate_hedging(
        S0, r, sigma, T, N, K, hedge_freq=1, num_paths=num_paths, seed=10
    )

    # Simulate weekly hedging
    _, _, _, _, all_errors_weekly, final_errors_weekly = simulate_hedging(
        S0, r, sigma, T, N, K, hedge_freq=5, num_paths=num_paths, seed=10
    )

    # Hypothesis test: Compare variances
    print("Hypothesis Test: Daily vs Weekly Hedging Error")
    hypothesis_test1(final_errors_daily, final_errors_weekly, label1="Daily Hedging", label2="Weekly Hedging")

    # Hedging error trajectories over time
    all_errors_daily = np.array(all_errors_daily)
    all_errors_weekly = np.array(all_errors_weekly)

    global_min = min(all_errors_daily.min(), all_errors_weekly.min())
    global_max = max(all_errors_daily.max(), all_errors_weekly.max())

    shared_ylim = (global_min, global_max)

    fig, axes = plt.subplots(1, 2, figsize=(18,6))
    
    plot_hedging_error(timesteps, all_errors_daily, ax=axes[0], title='Daily Hedging Error Over Time', ylim=shared_ylim)
    plot_hedging_error(timesteps, all_errors_weekly, ax=axes[1], title='Weekly Hedging Error Over Time', ylim=shared_ylim)
    
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "hedging_error_trajectories.png"), dpi=300)
    plt.show()

    # Histograms of final hedging errors
    fig2 = plot_final_hedging_error(
        [final_errors_daily, final_errors_weekly],
        ["Daily Hedging", "Weekly Hedging"]
    )

    fig2.savefig(os.path.join(output_dir, "final_hedging_error_histograms.png"), dpi=300)
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assignment 1.2")
    # parser.add_argument("--name", type=str, help="Your name")
    args = parser.parse_args()
    main()
