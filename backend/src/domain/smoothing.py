"""Additive Holt–Winters with a seven-day season and explicit initialization."""

from dataclasses import dataclass
from statistics import fmean

from .settings import DAYS_PER_WEEK


@dataclass
class HoltWinters:
    alpha: float
    beta: float
    gamma: float
    level: float
    trend: float
    seasonal: list[float]
    observed: int

    @classmethod
    def seed(cls, values: list[float], alpha: float, beta: float, gamma: float) -> "HoltWinters":
        """Initialize level, trend and week components from the first two cycles."""
        period = DAYS_PER_WEEK
        first, second = values[:period], values[period:2 * period]
        trend = (fmean(second) - fmean(first)) / period
        initial_level = fmean(first) - trend * (period - 1) / 2
        seasonal = [
            (earlier + later) / 2 - (initial_level + trend * (index + period / 2))
            for index, (earlier, later) in enumerate(zip(first, second))
        ]
        level = initial_level + trend * (2 * period - 1)
        return cls(alpha, beta, gamma, level, trend, seasonal, 2 * period)

    @classmethod
    def fit(cls, values: list[float], alpha: float, beta: float, gamma: float) -> "HoltWinters":
        model = cls.seed(values, alpha, beta, gamma)
        for actual in values[2 * DAYS_PER_WEEK:]:
            model.update(actual)
        return model

    def estimate(self, step: int = 1) -> float:
        """Point estimate for the day ``step`` days after the last observation."""
        phase = (self.observed + step - 1) % DAYS_PER_WEEK
        return max(0.0, self.level + step * self.trend + self.seasonal[phase])

    def update(self, actual: float) -> None:
        phase = self.observed % DAYS_PER_WEEK
        previous_level = self.level
        previous_season = self.seasonal[phase]
        self.level = self.alpha * (actual - previous_season) + (1 - self.alpha) * (self.level + self.trend)
        self.trend = self.beta * (self.level - previous_level) + (1 - self.beta) * self.trend
        self.seasonal[phase] = self.gamma * (actual - self.level) + (1 - self.gamma) * previous_season
        self.observed += 1

    def advance(self) -> None:
        """Move to the next weekday without absorbing a reading.

        Only the weekday pointer advances ("照走星期"); level, trend and the seasonal
        components stay exactly as they were after the last absorbed reading, so a skipped
        day truly leaves the model untouched ("读数暂不入模").
        """
        self.observed += 1

    def week_ahead(self) -> list[float]:
        return [self.estimate(step) for step in range(1, DAYS_PER_WEEK + 1)]
