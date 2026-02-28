import argparse
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt


def simulate_hedging(S0, r, sigma, T, N, K, hedge_freq=1, num_paths=1):
    dt = T/N
    timesteps = np.linspace(0, T, N+1)

    shares = np.zeros(len(timesteps))
    cash = np.zeros(len(timesteps))
    portfolio = np.zeros(len(timesteps))

    S = np.zeros(len(timesteps))
    S[0] = S0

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

    for _ in range(num_paths):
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
                shares[t] = delta # if delta >0, we buy shares, otherwise sell (negative)
                cash[t] = cash[t-1]*(1+r*dt) - (delta - shares[t-1]) * S[t]
            else: 
                shares[t] = shares[t-1]
                cash[t] = cash[t-1]*(1+r*dt)
            
            portfolio[t] = shares[t]*S[t] + cash[t]
        
        option_payoff = max(S[-1]-K, 0)
        hedging_error = portfolio[-1] - option_payoff

    return timesteps, S, C, shares, cash, hedging_error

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



    pass



def main():

    # Hedging simulation
    S0 = 100
    K = 99
    r = 0.06
    sigma = 0.2
    T = 1
    N = 252 * 60 * 60 # stock evolves every minute

    timesteps, S, C, shares, cash = simulate_hedging(S0, r, sigma, T, N, K)

    plot_delta_hedging(timesteps, S, C, shares, cash)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assignment 1.2")
    # parser.add_argument("--name", type=str, help="Your name")
    args = parser.parse_args()
    main()
