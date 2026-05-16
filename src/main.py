import argparse
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from strategies import MomentumStrategy, MeanReversionStrategy, MACDStrategy, BollingerBandsStrategy, RandomStrategy
from backtester import Backtester

plt.style.use("dark_background")


def parse_args():
    p = argparse.ArgumentParser(description="Algorithmic Trading Battle Simulator")
    p.add_argument("--ticker", default="SPY")
    p.add_argument("--start", default="2018-01-01")
    p.add_argument("--end", default="2024-01-01")
    p.add_argument("--capital", type=float, default=10000)
    p.add_argument("--cost", type=float, default=0.001, help="One-way transaction cost fraction")
    return p.parse_args()


def main():
    args = parse_args()
    data = yf.download(args.ticker, start=args.start, end=args.end, progress=False)
    if data.empty:
        raise RuntimeError(f"No data for {args.ticker}")

    contestants = [
        ("Momentum", MomentumStrategy()),
        ("Mean Reversion", MeanReversionStrategy()),
        ("MACD", MACDStrategy()),
        ("Bollinger", BollingerBandsStrategy()),
        ("Random", RandomStrategy(seed=42)),
    ]

    results = {}
    metrics = {}
    for name, strat in contestants:
        signals = strat.generate_signals(data)
        bt = Backtester(data, signals, initial_capital=args.capital, transaction_cost=args.cost)
        bt.run()
        results[name] = bt.results
        metrics[name] = bt.metrics()

    print(f"\n{'Strategy':<18} {'Return':>9} {'Sharpe':>8} {'Drawdown':>10} {'Calmar':>8} {'WinRate':>9}")
    print("-" * 65)
    for name, m in metrics.items():
        print(f"{name:<18} {m['Cumulative Return']:>9.1%} {m['Sharpe Ratio']:>8.2f} "
              f"{m['Max Drawdown']:>10.1%} {m['Calmar Ratio']:>8.2f} {m['Win Rate']:>9.1%}")

    # Animation
    dates = data.index
    COLORS = ["#00e5ff", "#ff4081", "#69ff47", "#ffea00", "#a259ff"]
    fig, ax = plt.subplots(figsize=(13, 7), facecolor="#181a20")
    ax.set_facecolor("#181a20")
    for spine in ax.spines.values():
        spine.set_color("#00e5ff")
    ax.tick_params(colors="#ccc")
    ax.grid(alpha=0.12)

    lines = {name: ax.plot([], [], label=name, color=COLORS[i], lw=2)[0]
             for i, (name, _) in enumerate(contestants)}

    scoreboard = ax.text(1.02, 0.97, "", transform=ax.transAxes, fontsize=11, va="top",
                         family="monospace", color="white",
                         bbox=dict(facecolor="#222", edgecolor="#00e5ff", boxstyle="round,pad=0.5"))
    leader_box = ax.text(0.5, 1.04, "", transform=ax.transAxes, fontsize=16,
                         ha="center", va="bottom", color="#ffea00", weight="bold")

    ax.set_title("Algorithmic Trading Battle Simulator", fontsize=16, color="#00e5ff", pad=24)
    ax.set_xlabel("Date", color="#aaa")
    ax.set_ylabel("Portfolio Value ($)", color="#aaa")
    ax.legend(loc="upper left", fontsize=11, frameon=False)

    def animate(i):
        if i == 0:
            for line in lines.values():
                line.set_data([], [])
            return list(lines.values()) + [scoreboard, leader_box]

        x = dates[:i]
        equities = {name: results[name]["Equity"].values[:i] for name in results}
        current_vals = {name: eq[-1] for name, eq in equities.items() if len(eq)}

        for name, line in lines.items():
            line.set_data(x, equities[name])

        ax.set_xlim(dates[0], dates[min(i, len(dates) - 1)])
        all_eq = np.concatenate(list(equities.values()))
        if len(all_eq):
            ax.set_ylim(np.min(all_eq) * 0.97, np.max(all_eq) * 1.03)

        # Scoreboard
        ranked = sorted(current_vals.items(), key=lambda kv: kv[1], reverse=True)
        board = "Strategy         $Value    Sharpe\n" + "─" * 38 + "\n"
        for rank, (name, val) in enumerate(ranked, 1):
            board += f"{rank}. {name:<14} ${val:>7,.0f}  {metrics[name]['Sharpe Ratio']:>5.2f}\n"
        scoreboard.set_text(board)

        winner = ranked[0][0]
        for j, (name, line) in enumerate(lines.items()):
            line.set_alpha(1.0 if name == winner else 0.45)
            line.set_linewidth(3.0 if name == winner else 1.5)
        leader_box.set_text(f"Leading: {winner}")

        return list(lines.values()) + [scoreboard, leader_box]

    ani = animation.FuncAnimation(fig, animate, frames=len(dates) + 20,
                                  interval=35, blit=False, repeat=False)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
