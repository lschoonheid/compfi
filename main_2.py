import argparse
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt


def simulate_hedging(S0, r, sigma, T, N, K, num_paths=1):
    dt = T/N
    timesteps = np.arange(0, T+dt, dt)

    shares = np.zeros(len(timesteps))
    cash = np.zeros(len(timesteps))

    S = np.zeros(len(timesteps))
    S[0] = S0

    deltas = []
    # Initial option price and delta 
    if T != 0: 
        d1 = (np.log(S0/K)+(r+1/2*sigma**2)*T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma*np.sqrt(T)

        C = np.zeros(len(timesteps))
        C[0] = S0*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)

        delta0 = norm.cdf(d1)
        shares[0] = delta0
        cash[0] = C[0] - delta0 * S0

    for _ in range(num_paths):
        for t in range(1, len(timesteps)):
            Z = np.random.normal(0,1)
            S[t] = S[t-1] + r * S[t-1] * dt + sigma * S[t-1] * np.sqrt(dt) * Z # stock price 

            tau = T - timesteps[t]

            if tau > 0: 
                d1 = (np.log(S[t]/K)+(r+1/2*sigma**2)*tau) / (sigma * np.sqrt(tau))
                d2 = d1 - sigma*np.sqrt(tau)
                delta = norm.cdf(d1)
                C[t] = S[t]*norm.cdf(d1) - K*np.exp(-r*tau)*norm.cdf(d2) # option price
            else:
                tau = 1.0 if S[t] > K else 0.0
                C[t] = max(S[t] - K, 0)
            
            shares[t] = delta # if delta >0, we buy shares, otherwise sell (negative)
            cash[t] = cash[t-1]*(1+r*dt) - (delta - shares[t-1]) * S[t]

    return timesteps, S, C, shares, cash

def plot_delta_hedging(timesteps, S, C, shares, cash):
    """ 
    Plots one trajectory of the stock price, option price, and cash position over time.
    """

    plt.figure(figsize=(12,6))
    plt.plot(timesteps, S, label='Stock Price', color='blue')
    plt.plot(timesteps, C, label='Option Price', color='#aec7e8')
    plt.plot(timesteps, cash, label='Cash Position', color='#ff9896')
    plt.xlabel('Time (Years)')
    plt.ylabel('Value')
    plt.title('Discrete-Time Delta Hedging Simulation')
    plt.legend()
    plt.show()


def main():

    # Hedging simulation
    S0 = 100
    K = 99
    r = 0.06
    sigma = 0.2
    T = 1
    N = 252

    timesteps, S, C, shares, cash = simulate_hedging(S0, r, sigma, T, N, K)
    
    plot_delta_hedging(timesteps, S, C, shares, cash)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assignment 1.2")
    # parser.add_argument("--name", type=str, help="Your name")
    args = parser.parse_args()
    main()
