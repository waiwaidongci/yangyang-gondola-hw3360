"""Leak-screen and dispatch reconciliation behaviour, exercised through ``analyze``."""

import pytest

from src.domain import leaks
from src.domain.project import analyze, demo_rows


def demo_with_spike(offset=450.0, holdout_position=4):
    rows = demo_rows()
    holdout = [index for index, row in enumerate(rows) if row["split"] == "holdout"]
    index = holdout[holdout_position]
    rows[index]["liters"] = round(rows[index]["liters"] + offset, 1)
    return rows, rows[index]["date"]


def leak_rows(result):
    table = next(item for item in result["tables"] if item["key"] == "leak_screening")
    return {row["date"]: row for row in table["rows"]}


def dispatch_groups(result):
    table = next(item for item in result["tables"] if item["key"] == "leak_dispatch")
    grouped = {"可派": [], "仍待回执": []}
    for row in table["rows"]:
        grouped[row["group"]].append(row["date"])
    return grouped


def test_demo_baseline_unchanged_and_clean():
    result = analyze(demo_rows(), {})
    assert result["metrics"]["季节平滑 MAE（升）"] == 9.396995
    assert result["metrics"]["季节朴素 MAE（升）"] == 37.664286
    assert result["metrics"]["下一周点预测合计（升）"] == 10081.551694
    assert result["metrics"]["需协调天数"] == 3
    assert result["metrics"]["疑漏日数"] == 0
    assert result["dispatch"] == {"dispatchable": [], "awaiting": [], "alerts": []}


def test_spike_is_reported_and_kept_out_of_model():
    rows, day = demo_with_spike()
    result = analyze(rows, {})
    screen = leak_rows(result)[day]
    assert screen["alert"] == "是"
    assert screen["absorbed"] == "否"
    assert screen["status"] == leaks.DISPATCHABLE
    assert dispatch_groups(result)["可派"] == [day]
    # Every observed day after the two-week seed is screened, so the spike still occupies
    # its weekday even though its reading never enters the model.
    assert day in leak_rows(result)


def test_threshold_is_adjustable():
    rows, day = demo_with_spike(offset=200.0)
    below = analyze(rows, {"leak_threshold_liters": 300})
    above = analyze(rows, {"leak_threshold_liters": 150})
    assert leak_rows(below)[day]["alert"] == "否"
    assert leak_rows(above)[day]["alert"] == "是"


def test_verified_leak_is_excluded_even_under_threshold():
    rows, day = demo_with_spike(offset=100.0)
    result = analyze(rows, {}, {"verifications": [{"date": day, "outcome": "leak"}]})
    screen = leak_rows(result)[day]
    assert screen["alert"] == "否"          # not an open suspicion once verified
    assert screen["absorbed"] == "否"       # but explicitly kept out of the model
    assert screen["status"] == leaks.RESOLVED_LEAK
    assert result["metrics"]["查实漏水日数"] == 1


def test_verified_extra_wash_is_absorbed_from_original_day():
    rows, day = demo_with_spike()
    plain = analyze(rows, {})
    washed = analyze(rows, {}, {"verifications": [{"date": day, "outcome": "extra_wash"}]})
    assert leak_rows(washed)[day]["status"] == leaks.RESOLVED_WASH
    assert leak_rows(washed)[day]["absorbed"] == "是"
    assert washed["metrics"]["查实加洗日数"] == 1
    assert washed["metrics"]["下一周点预测合计（升）"] != plain["metrics"]["下一周点预测合计（升）"]


def test_late_verification_rejudges_later_days():
    """A verified leak excludes a reading that was under threshold, changing later estimates."""
    rows, day = demo_with_spike(offset=100.0, holdout_position=2)
    plain = analyze(rows, {})
    leak = analyze(rows, {}, {"verifications": [{"date": day, "outcome": "leak"}]})
    plain_rows = leak_rows(plain)
    leak_rows_map = leak_rows(leak)
    # Under threshold the reading is normally absorbed; the late leak verdict excludes it.
    assert plain_rows[day]["absorbed"] == "是"
    assert leak_rows_map[day]["absorbed"] == "否"
    later = [d for d in plain_rows if d > day]
    assert later
    assert any(plain_rows[d]["estimate_liters"] != leak_rows_map[d]["estimate_liters"] for d in later)


def test_withdrawal_stops_new_dispatch_but_sent_receipts_persist():
    rows, day = demo_with_spike()
    first = analyze(rows, {})
    assert dispatch_groups(first)["可派"] == [day]
    # Send that date, then re-judge it as an extra wash: alert gone, but the receipt is owed.
    sent = [{"date": day, "dispatched_at": "2026-10-31T07:00:00+00:00"}]
    withdrawn = analyze(rows, {}, {"verifications": [{"date": day, "outcome": "extra_wash"}],
                                   "dispatches": sent, "previous_alerts": [day]})
    screen = leak_rows(withdrawn)[day]
    assert screen["alert"] == "否"
    assert screen["status"] == leaks.RESOLVED_WASH  # verdict wins over receipt bookkeeping

    # A plain withdrawal (no verdict) with a prior dispatch still awaits a receipt.
    withdrawn_only = analyze(rows, {}, {"dispatches": sent, "previous_alerts": [day]})
    assert leak_rows(withdrawn_only)[day]["status"] == leaks.AWAITING
    groups = dispatch_groups(withdrawn_only)
    assert day not in groups["可派"]
    assert day in groups["仍待回执"]


def test_late_verdict_withdraws_later_alert_then_stops_dispatch():
    """Absorbing an earlier suspected day raises the model, withdrawing a later alert."""
    rows = demo_rows()
    holdout = [index for index, row in enumerate(rows) if row["split"] == "holdout"]
    earlier, later = holdout[4], holdout[5]
    first, second = rows[earlier]["date"], rows[later]["date"]
    original = {index: rows[index]["liters"] for index in (earlier, later)}
    rows[earlier]["liters"] = round(original[earlier] + 420.0, 1)
    rows[later]["liters"] = round(original[later] + 360.0, 1)

    plain = analyze(rows, {})
    assert leak_rows(plain)[first]["status"] == leaks.DISPATCHABLE
    assert leak_rows(plain)[second]["status"] == leaks.DISPATCHABLE

    rejudged = analyze(rows, {}, {"verifications": [{"date": first, "outcome": "extra_wash"}],
                                  "previous_alerts": [first, second]})
    assert leak_rows(rejudged)[second]["status"] == leaks.WITHDRAWN
    assert second not in dispatch_groups(rejudged)["可派"]

    # If the later date had already been sent before this batch, it still owes a receipt.
    resent = analyze(rows, {}, {"verifications": [{"date": first, "outcome": "extra_wash"}],
                                "previous_alerts": [first, second],
                                "dispatches": [{"date": second, "dispatched_at": "2026-11-01T06:00:00+00:00"}]})
    assert leak_rows(resent)[second]["status"] == leaks.AWAITING


def test_withdrawn_date_never_sent_is_not_dispatched():
    rows, day = demo_with_spike()
    # Simulate the alert having existed in an earlier batch but never being dispatched.
    result = analyze(rows, {}, {"previous_alerts": [day], "dispatches": []})
    screen = leak_rows(result)[day]
    assert screen["alert"] == "是"          # still an open suspicion in this batch
    # Now make it withdraw by verifying as a wash without any dispatch.
    result2 = analyze(rows, {}, {"verifications": [{"date": day, "outcome": "extra_wash"}],
                                 "previous_alerts": [day]})
    assert leak_rows(result2)[day]["status"] == leaks.RESOLVED_WASH
    assert day not in dispatch_groups(result2)["可派"]


def test_verification_after_withdrawal_still_rejudges():
    rows, day = demo_with_spike()
    # First batch: suspected and sent. Second batch: no verdict, still awaiting receipt.
    sent = [{"date": day, "dispatched_at": "2026-10-31T07:00:00+00:00"}]
    batch2 = analyze(rows, {}, {"dispatches": sent, "previous_alerts": [day]})
    assert leak_rows(batch2)[day]["status"] == leaks.AWAITING
    # A verification that arrives afterwards still feeds the replay and resolves the day.
    batch3 = analyze(rows, {}, {"dispatches": sent, "previous_alerts": [day],
                                "verifications": [{"date": day, "outcome": "leak"}]})
    assert leak_rows(batch3)[day]["status"] == leaks.RESOLVED_LEAK
    assert leak_rows(batch3)[day]["absorbed"] == "否"


def test_dispatch_list_only_lists_dispatchable_and_awaiting():
    rows, day = demo_with_spike(offset=450.0, holdout_position=4)
    _, other = demo_with_spike(offset=520.0, holdout_position=10)
    index = {row["date"]: position for position, row in enumerate(rows)}
    rows[index[day]]["liters"] = round(rows[index[day]]["liters"] + 450.0, 1)
    rows[index[other]]["liters"] = round(rows[index[other]]["liters"] + 520.0, 1)
    sent = [{"date": other, "dispatched_at": "2026-11-01T06:30:00+00:00"}]
    result = analyze(rows, {}, {"dispatches": sent})
    groups = dispatch_groups(result)
    assert day in groups["可派"]
    assert other in groups["仍待回执"]
    assert set(groups["可派"]) | set(groups["仍待回执"]) == {day, other}


def test_invalid_inputs_are_rejected():
    rows, day = demo_with_spike()
    with pytest.raises(ValueError):
        analyze(rows, {}, {"verifications": [{"date": day, "outcome": "nonsense"}]})
    with pytest.raises(ValueError):
        analyze(rows, {}, {"verifications": [{"date": day, "outcome": "leak"},
                                             {"date": day, "outcome": "leak"}]})
    with pytest.raises(ValueError):
        analyze(rows, {}, {"verifications": [{"date": "1999-01-01", "outcome": "leak"}]})
    with pytest.raises(ValueError):
        analyze(rows, {}, {"previous_alerts": ["1999-01-01"]})
    with pytest.raises(ValueError):
        analyze(rows, {}, {"dispatches": [{"date": "1999-01-01"}]})
    with pytest.raises(ValueError):
        analyze(rows, {}, {"unknown": []})
    with pytest.raises(ValueError):
        analyze(rows, {"leak_threshold_liters": 0})


def test_verification_of_withdrawn_date_still_applies():
    """A verdict for a day that no longer trips the test still feeds the replay."""
    rows, day = demo_with_spike(offset=100.0)   # under threshold, would be absorbed normally
    result = analyze(rows, {}, {"previous_alerts": [day], "verifications": [{"date": day, "outcome": "leak"}]})
    screen = leak_rows(result)[day]
    assert screen["status"] == leaks.RESOLVED_LEAK
    assert screen["absorbed"] == "否"


def test_threshold_default_and_bounds():
    rows, day = demo_with_spike(offset=310.0)
    assert leak_rows(analyze(rows, {}))[day]["alert"] == "是"   # default 300 < 310
    assert leak_rows(analyze(rows, {"leak_threshold_liters": 320}))[day]["alert"] == "否"


def test_suspicion_advances_weekday_not_reading():
    """Skipping a reading must leave level/trend/season untouched except for the phase."""
    from src.domain.smoothing import HoltWinters
    model = HoltWinters.seed([10.0] * 7 + [12.0] * 7, 0.35, 0.12, 0.25)
    before = (model.level, model.trend, tuple(model.seasonal))
    model.advance()
    assert (model.level, model.trend, tuple(model.seasonal)) == before
    assert model.observed == 15
