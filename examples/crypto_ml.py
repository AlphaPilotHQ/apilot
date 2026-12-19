"""A weekly crypto long/short portfolio. Compare all seven rebalance days.

pip install 'apilot[training]'
python examples/crypto_ml.py
"""

from datetime import datetime
from statistics import median

from apilot import BarData, Strategy
from apilot.factor.expression import required_columns
from apilot.factor.model import ModelSnapshot
from apilot.factor.research import factor_test
from apilot.factor.training import train_model
from apilot.strategies.backtest import BacktestEngine, load_backtest_bars
from apilot.strategies.engine import MarketGrid

research = {
    "instruments": ["all_top50pct"],
    "interval": "1d",
    "start": "2021-01-01",
    "end": "2024-12-31",
}

# Does a coin near its previous 20-day high tend to outperform its peers?
breakout = "close / delay(max(high, 20), 1) - 1"
(signal,) = factor_test(
    **research, factors={"breakout": breakout}, periods=[1, 3, 7, 14], models={}
)
print("Breakout Rank IC:", signal["rank_ic"])

# The last fifth of the dates is used for early stopping, not testing.
features = {
    "breakout": breakout,
    "buy_flow": "sum(taker_buy_volume, 5) / sum(volume, 5)",
    "buy_surge": "taker_buy_volume / volume - sum(taker_buy_volume, 20) / sum(volume, 20)",
    "impact": "close / vwap - 1",
    "volume_surge": "volume / mean(volume, 20)",
    "crowding": "account_ratio / mean(account_ratio, 20)",
    "whales": "top_position_ratio / account_ratio",
    "oi_growth": "open_interest / delay(open_interest, 7) - 1",
    "carry": "mean(binance_funding_rate, 3)",
    "risk": "std(close / delay(close, 1) - 1, 20)",
    "trade_size": "sum(volume * vwap, 7) / sum(trade_count, 7)",
}
trained = train_model(
    **research, algorithm="lightgbm", horizon=7, groups=[], factors=features
)
model = ModelSnapshot.model_validate(trained["model"])
print("Feature gains:", model.importance)

# The final training and validation labels need seven more days of prices.
factors = {"score": "predict('m_crypto')", "risk": features["risk"]}
models = {"m_crypto": model}
bars = load_backtest_bars(
    model.instruments,
    model.interval,
    start=model.usable_after,
    end=datetime(2026, 11, 30),
    columns=required_columns(factors, models),
)
grid = MarketGrid(bars, model.instruments, model.interval, factors, models)


def backtest(weekday: int, cost: float) -> BacktestEngine:
    class WeeklyLongShort(Strategy):
        def on_data(self, bars: dict[str, BarData]) -> None:
            if next(iter(bars.values())).datetime.weekday() != weekday:
                return
            risk = {
                i: b.get("risk")
                for i, b in bars.items()
                if not b.is_stale and b.get("risk") > 0
            }
            cutoff = median(risk.values())
            ranked = sorted(
                (i for i in risk if risk[i] <= cutoff),
                key=lambda i: bars[i].get("score"),
            )
            n = len(ranked) // 5
            weights = {}
            # 100% long, 100% short. Floor daily volatility at 2% for sizing only.
            for side, group in [(-1, ranked[:n]), (1, ranked[len(ranked) - n :])]:
                inv = {i: 1 / max(0.02, risk[i]) for i in group}
                total = sum(inv.values())
                weights.update({i: side * w / total for i, w in inv.items()})
            self.rebalance(weights)

    engine = BacktestEngine(
        grid, WeeklyLongShort, start=model.usable_after, friction_rate=cost
    )
    engine.run()
    return engine


# These dates informed the portfolio design. They are not an untouched holdout.
for day, name in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]):
    for bps in (3, 9.5):
        stats = backtest(day, bps / 10_000).stats
        print(
            f"{name} {bps:3} bps: return {stats['total_return']:.2%}, "
            f"annualized {stats['annual_return']:.2%}, drawdown {stats['max_drawdown']:.2%}"
        )
