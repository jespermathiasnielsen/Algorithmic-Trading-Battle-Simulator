import numpy as np
import pandas as pd


class Backtester:
    def __init__(self, data: pd.DataFrame, signals: pd.DataFrame,
                 initial_capital: float = 10000, transaction_cost: float = 0.001):
        self.data = data
        self.signals = signals
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.results = None

    def run(self) -> pd.DataFrame:
        close = self.data["Close"].squeeze()
        positions = self.signals["signal"].shift(1).fillna(0).values.flatten()
        returns = close.pct_change().fillna(0).values.flatten()
        trades = np.abs(np.diff(positions, prepend=positions[0]))

        equity = np.zeros(len(returns))
        equity[0] = self.initial_capital
        for i in range(1, len(returns)):
            gross = float(returns[i]) * float(positions[i])
            cost = float(trades[i]) * self.transaction_cost
            equity[i] = equity[i - 1] * (1 + gross - cost)

        self.results = pd.DataFrame({
            "Equity": equity,
            "Returns": returns,
            "Position": positions,
        }, index=self.data.index)
        return self.results

    def _ensure_run(self):
        if self.results is None:
            self.run()

    def cumulative_return(self) -> float:
        self._ensure_run()
        return self.results["Equity"].iloc[-1] / self.initial_capital - 1

    def sharpe_ratio(self) -> float:
        self._ensure_run()
        r = self.results["Returns"]
        return float(np.sqrt(252) * r.mean() / (r.std() + 1e-10))

    def max_drawdown(self) -> float:
        self._ensure_run()
        eq = self.results["Equity"]
        return float(((eq - eq.cummax()) / eq.cummax()).min())

    def calmar_ratio(self) -> float:
        """Annualised return divided by max drawdown (magnitude)."""
        self._ensure_run()
        n_years = len(self.results) / 252
        ann_return = self.cumulative_return() / max(n_years, 1e-5)
        mdd = abs(self.max_drawdown())
        return ann_return / (mdd + 1e-10)

    def win_rate(self) -> float:
        self._ensure_run()
        r = self.results["Returns"]
        wins = (r > 0).sum()
        total = (r != 0).sum()
        return float(wins / total) if total > 0 else 0.0

    def metrics(self) -> dict:
        return {
            "Cumulative Return": self.cumulative_return(),
            "Sharpe Ratio": self.sharpe_ratio(),
            "Max Drawdown": self.max_drawdown(),
            "Calmar Ratio": self.calmar_ratio(),
            "Win Rate": self.win_rate(),
        }
