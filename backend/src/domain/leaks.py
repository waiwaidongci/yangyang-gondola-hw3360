"""Screen morning makeup water for suspected leaks and reconcile dispatch receipts.

Replay rules
------------
* Each observed day after the two-week initialization window is first estimated with the
  seasonal smoother; a reading above ``estimate + threshold`` trips the suspicion test.
* A tripped day still advances the weekly cycle but its reading stays out of the model
  ("照走星期，读数暂不入模"), so it remains an open suspicion until verified.
* A verified leak is excluded from the model even if it never tripped the test
  ("查实漏水就排除").
* A verified extra wash is fed back into the model from its original day
  ("查实加洗就从原日入模"), so a late verdict re-judges every later day and can add or
  withdraw later suspicions ("晚到的核查记录要重判后续疑漏").

Dispatch rules
--------------
Dispatch is monotonic.  After a whole re-judgment batch takes effect a date whose alert
is withdrawn stops being dispatched, while a date already sent before that point keeps
awaiting its verification receipt ("撤警的日期停派，生效前已派的照收回执").  A verification
received after a withdrawal still feeds the replay ("撤警后收到的查实结论也参与重判").
"""

from dataclasses import dataclass
from datetime import date

from .settings import DAYS_PER_WEEK, WEEKDAYS
from .smoothing import HoltWinters

LEAK = "leak"
EXTRA_WASH = "extra_wash"
VERDICTS = (LEAK, EXTRA_WASH)

DISPATCHABLE = "可派"
AWAITING = "仍待回执"
RESOLVED_LEAK = "查实漏水"
RESOLVED_WASH = "查实加洗"
WITHDRAWN = "撤警"
NORMAL = "常规"

VERDICT_LABELS = {LEAK: RESOLVED_LEAK, EXTRA_WASH: RESOLVED_WASH}


@dataclass(frozen=True)
class ScreeningDay:
    date: str
    weekday: str
    estimate: float
    actual: float
    excess: float
    threshold: int
    verdict: str | None
    triggered: bool
    absorbed: bool
    dispatched_at: str
    previously_alerted: bool

    @property
    def verified(self) -> bool:
        return self.verdict is not None

    @property
    def dispatched(self) -> bool:
        return bool(self.dispatched_at)

    @property
    def alert(self) -> bool:
        """Open suspicion that still needs a dispatch or a receipt."""
        return self.triggered and not self.verified

    @property
    def dispatchable(self) -> bool:
        return self.alert and not self.dispatched

    @property
    def awaiting(self) -> bool:
        return self.dispatched and not self.verified

    @property
    def withdrawn(self) -> bool:
        return self.previously_alerted and not self.alert and not self.dispatched

    @property
    def status(self) -> str:
        if self.verified:
            return VERDICT_LABELS[self.verdict]
        if self.awaiting:
            return AWAITING
        if self.dispatchable:
            return DISPATCHABLE
        if self.withdrawn:
            return WITHDRAWN
        return NORMAL

    def row(self) -> dict:
        return {
            "date": self.date, "weekday": self.weekday, "estimate_liters": self.estimate,
            "actual_liters": self.actual, "excess_liters": self.excess, "threshold_liters": self.threshold,
            "verdict": VERDICT_LABELS.get(self.verdict, ""), "absorbed": "是" if self.absorbed else "否",
            "alert": "是" if self.alert else "否", "status": self.status, "dispatched_at": self.dispatched_at,
        }


def screening_start(observations: list[dict]) -> int:
    """First day that has a model estimate; the seed consumes the first two weeks."""
    return 2 * DAYS_PER_WEEK


def screened_dates(observations: list[dict]) -> set[str]:
    return {row["date"] for row in observations[screening_start(observations):]}


def _index_dates(observations, items, label):
    allowed = screened_dates(observations)
    indexed = {}
    for item in items or []:
        if not isinstance(item, dict) or "date" not in item:
            raise ValueError(f"{label}须包含日期。")
        day = item["date"]
        if day not in allowed:
            raise ValueError(f"{label}日期 {day} 不在可筛查的实测区段内。")
        if day in indexed:
            raise ValueError(f"日期 {day} 存在多条{label}。")
        indexed[day] = item
    return indexed


def index_verifications(observations: list[dict], verifications: list[dict] | None) -> dict[str, str]:
    indexed = {}
    for day, item in _index_dates(observations, verifications, "核查记录").items():
        outcome = item.get("outcome")
        if outcome not in VERDICTS:
            raise ValueError("核查结论须为 leak 或 extra_wash。")
        indexed[day] = outcome
    return indexed


def index_dispatches(observations: list[dict], dispatches: list[dict] | None) -> dict[str, str]:
    return {day: str(item.get("dispatched_at") or "已派")
            for day, item in _index_dates(observations, dispatches, "派发记录").items()}


def _previous_alerts(observations: list[dict], previous_alerts: list[str] | None) -> set[str]:
    allowed = screened_dates(observations)
    for day in previous_alerts or []:
        if day not in allowed:
            raise ValueError(f"上次疑漏日期 {day} 不在可筛查的实测区段内。")
    return set(previous_alerts or [])


def _replay(values, start, alpha, beta, gamma, threshold, verdicts):
    model = HoltWinters.seed(values[:start], alpha, beta, gamma)
    replay = []
    for index in range(start, len(values)):
        estimate = model.estimate(1)
        actual = values[index]
        verdict = verdicts.get(index)
        triggered = actual - estimate > threshold
        if verdict == LEAK:
            absorbed = False
        elif verdict == EXTRA_WASH:
            absorbed = True
        else:
            absorbed = not triggered
        replay.append((index, estimate, actual, verdict, triggered, absorbed))
        if absorbed:
            model.update(actual)
        else:
            model.advance()
    return replay, model


def assess(observations: list[dict], threshold: int, alpha: float, beta: float, gamma: float,
           verifications: list[dict] | None = None, dispatches: list[dict] | None = None,
           previous_alerts: list[str] | None = None) -> dict:
    """Return screening rows, dispatch/receipt groups and the resulting model state."""
    values = [row["liters"] for row in observations]
    start = screening_start(observations)
    verdicts = index_verifications(observations, verifications)
    dispatched = index_dispatches(observations, dispatches)
    prior = _previous_alerts(observations, previous_alerts)
    by_index = {index: verdicts.get(observations[index]["date"]) for index in range(start, len(values))}
    replay, model = _replay(values, start, alpha, beta, gamma, threshold, by_index)
    days = []
    for index, estimate, actual, verdict, triggered, absorbed in replay:
        row = observations[index]
        days.append(ScreeningDay(
            row["date"], WEEKDAYS[date.fromisoformat(row["date"]).weekday()], estimate, actual,
            actual - estimate, threshold, verdict, triggered, absorbed,
            dispatched.get(row["date"], ""), row["date"] in prior,
        ))
    return {
        "days": days,
        "model": model,
        "dispatchable": [day for day in days if day.dispatchable],
        "awaiting": [day for day in days if day.awaiting],
        "withdrawn": [day for day in days if day.withdrawn],
        "verified": [day for day in days if day.verified],
    }


def current_alerts(result: dict) -> list[str]:
    """Open alert dates of this batch, used as ``previous_alerts`` for the next batch."""
    return [day.date for day in result["days"] if day.alert]


def metrics(result: dict) -> dict[str, int]:
    days = result["days"]
    return {
        "疑漏日数": sum(day.triggered for day in days),
        "可派日数": len(result["dispatchable"]),
        "仍待回执日数": len(result["awaiting"]),
        "撤警日数": len(result["withdrawn"]),
        "查实漏水日数": sum(day.verdict == LEAK for day in days),
        "查实加洗日数": sum(day.verdict == EXTRA_WASH for day in days),
    }
