# Algorithmic Trading Battle Simulator

Animated head-to-head backtest comparison of five trading strategies. Strategies compete on the same historical price series with a live equity race animation that updates the scoreboard and highlights the current leader at each bar. Includes transaction cost modelling and a full performance metrics table.

## Strategies

| Strategy | Logic |
|---|---|
| Momentum | 20/50 moving average crossover — long when short MA > long MA |
| Mean Reversion | RSI-14 — long below 30, short above 70 |
| MACD | MACD/signal crossover — long when MACD > signal line |
| Bollinger Bands | 20-day bands (2σ) — long below lower, short above upper |
| Random | Random long/flat/short baseline for benchmarking |

## Metrics reported

- Cumulative return
- Annualised Sharpe ratio
- Maximum drawdown
- Calmar ratio (annualised return / max drawdown)
- Win rate

## Installation

```bash
git clone https://github.com/jespermathiasnielsen/Algorithmic-Trading-Battle-Simulator.git
cd Algorithmic-Trading-Battle-Simulator
pip install -r requirements.txt
```

## Usage

```bash
# Default: SPY 2018–2024, $10,000 starting capital
python src/main.py

# Custom asset and parameters
python src/main.py --ticker QQQ --start 2015-01-01 --end 2024-01-01 --capital 50000

# Higher transaction cost to simulate crypto or less liquid markets
python src/main.py --ticker BTC-USD --cost 0.003
```

## CLI arguments

| Argument | Default | Description |
|---|---|---|
| `--ticker` | `SPY` | Yahoo Finance ticker |
| `--start` | `2018-01-01` | Backtest start date |
| `--end` | `2024-01-01` | Backtest end date |
| `--capital` | `10000` | Initial capital |
| `--cost` | `0.001` | One-way transaction cost (0.001 = 10bps) |

## Transaction costs

Each strategy turn (change in position) incurs a cost equal to `--cost` fraction of the position. A long-to-short reversal incurs 2× cost. This penalises high-turnover strategies such as RSI and Bollinger Bands relative to the lower-turnover momentum approach.

## Animation

The race renders in real time using Matplotlib FuncAnimation. The current leader is highlighted at full opacity while trailing strategies are dimmed. The right-hand scoreboard shows current portfolio value and Sharpe ratio ranked by equity.

## License

MIT
