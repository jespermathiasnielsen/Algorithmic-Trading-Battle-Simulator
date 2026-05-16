import numpy as np
import pandas as pd


class MomentumStrategy:
    """Moving average crossover: long when short MA > long MA, flat otherwise."""

    def __init__(self, short_window: int = 20, long_window: int = 50):
        self.short_window = short_window
        self.long_window = long_window

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        close = data["Close"].squeeze()
        signals = pd.DataFrame(index=data.index)
        signals["short_ma"] = close.rolling(self.short_window, min_periods=1).mean()
        signals["long_ma"] = close.rolling(self.long_window, min_periods=1).mean()
        signals["signal"] = np.where(signals["short_ma"] > signals["long_ma"], 1.0, 0.0)
        signals["positions"] = signals["signal"].diff().fillna(0)
        return signals


class MeanReversionStrategy:
    """RSI mean reversion: long below lower band, short above upper band."""

    def __init__(self, rsi_period: int = 14, lower: int = 30, upper: int = 70):
        self.rsi_period = rsi_period
        self.lower = lower
        self.upper = upper

    def _rsi(self, series: pd.Series) -> pd.Series:
        delta = series.diff()
        gain = delta.clip(lower=0).rolling(self.rsi_period, min_periods=1).mean()
        loss = (-delta.clip(upper=0)).rolling(self.rsi_period, min_periods=1).mean()
        return 100 - (100 / (1 + gain / (loss + 1e-10)))

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        close = data["Close"].squeeze()
        signals = pd.DataFrame(index=data.index)
        signals["rsi"] = self._rsi(close)
        signals["signal"] = np.where(signals["rsi"] < self.lower, 1.0,
                                     np.where(signals["rsi"] > self.upper, -1.0, 0.0))
        signals["positions"] = signals["signal"].diff().fillna(0)
        return signals


class MACDStrategy:
    """MACD crossover: long when MACD line crosses above signal, flat/short on reverse."""

    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9):
        self.fast = fast
        self.slow = slow
        self.signal = signal

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        close = data["Close"].squeeze()
        signals = pd.DataFrame(index=data.index)
        ema_fast = close.ewm(span=self.fast, adjust=False).mean()
        ema_slow = close.ewm(span=self.slow, adjust=False).mean()
        macd = ema_fast - ema_slow
        sig = macd.ewm(span=self.signal, adjust=False).mean()
        signals["macd"] = macd
        signals["signal_line"] = sig
        signals["signal"] = np.where(macd > sig, 1.0, -1.0)
        signals["positions"] = signals["signal"].diff().fillna(0)
        return signals


class BollingerBandsStrategy:
    """Bollinger Band mean reversion: long below lower band, short above upper."""

    def __init__(self, window: int = 20, n_std: float = 2.0):
        self.window = window
        self.n_std = n_std

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        close = data["Close"].squeeze()
        signals = pd.DataFrame(index=data.index)
        ma = close.rolling(self.window, min_periods=1).mean()
        std = close.rolling(self.window, min_periods=1).std()
        signals["upper"] = ma + self.n_std * std
        signals["lower"] = ma - self.n_std * std
        signals["signal"] = np.where(close < signals["lower"], 1.0,
                                     np.where(close > signals["upper"], -1.0, 0.0))
        signals["positions"] = signals["signal"].diff().fillna(0)
        return signals


class RandomStrategy:
    """Random baseline: buys, sells, or holds randomly at each step."""

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        signals = pd.DataFrame(index=data.index)
        signals["signal"] = self.rng.choice([1.0, 0.0, -1.0], size=len(data)).astype(float)
        signals["positions"] = signals["signal"].diff().fillna(0)
        return signals
