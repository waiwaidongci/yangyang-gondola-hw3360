"""Business entry points consumed by the catalog, seed and calculation worker."""

from . import baseline, leaks, reports
from .backtest import error_summary, roll_origins
from .fixtures import demo_rows
from .records import normalize_rows
from .settings import DAYS_PER_WEEK, SPEC, parse_settings
from .smoothing import HoltWinters

__all__ = ["SPEC", "demo_rows", "normalize_rows", "analyze"]

_LEAK_INPUT_KEYS = ("verifications", "dispatches", "previous_alerts")


def _leak_inputs(inputs: dict | None) -> dict:
    if inputs is None:
        return {key: [] for key in _LEAK_INPUT_KEYS}
    if not isinstance(inputs, dict) or inputs.keys() - set(_LEAK_INPUT_KEYS):
        raise ValueError("核查与派发输入包含未定义字段。")
    return {key: inputs.get(key) or [] for key in _LEAK_INPUT_KEYS}


def analyze(rows: list[dict], settings: dict, inputs: dict | None = None) -> dict:
    options = parse_settings(settings)
    leak_inputs = _leak_inputs(inputs)
    ordered = normalize_rows(rows)
    observations, pending = ordered[:-DAYS_PER_WEEK], ordered[-DAYS_PER_WEEK:]
    train = [row["liters"] for row in observations if row["split"] == "train"]
    values = [row["liters"] for row in observations]

    # The operational model excludes suspected and leak-verified readings while still
    # advancing their weekday, and absorbs verified extra washes from their original day.
    screening = leaks.assess(
        observations, options["leak_threshold_liters"],
        options["alpha"], options["beta"], options["gamma"],
        leak_inputs["verifications"], leak_inputs["dispatches"], leak_inputs["previous_alerts"],
    )
    model = screening["model"]
    forecasts = model.week_ahead()

    # The rolling backtest stays a historical accuracy check that pairs every prediction
    # with the recorded actual, independent of today's leak verdicts.
    audit_model = HoltWinters.fit(train, options["alpha"], options["beta"], options["gamma"])
    checks = roll_origins(observations, len(train), audit_model)
    accuracy = error_summary(checks)

    handover = reports.handover([row["date"] for row in pending], forecasts,
                                baseline.week_ahead(values, len(values)), options["staging_limit_liters"])
    origins = len(checks) // DAYS_PER_WEEK
    short_days = sum(row["shortfall_liters"] > 0 for row in handover["rows"])
    overall = accuracy[0]
    warnings = []
    if overall["mae_delta_liters"] > 0:
        warnings.append("本次留出区季节平滑 MAE 高于季节朴素，请在签核前查阅分步误差。")
    if origins == 1:
        warnings.append("留出区仅覆盖一个七日起点，误差对照的时间覆盖有限。")
    if short_days:
        warnings.append(f"有 {short_days} 天备水需求超过早班上限，请在交班前协调水源。")
    leak_counts = leaks.metrics(screening)
    if leak_counts["可派日数"]:
        warnings.append(f"有 {leak_counts['可派日数']} 天疑漏可派核查，请按派发清单安排复检。")
    if leak_counts["仍待回执日数"]:
        warnings.append(f"有 {leak_counts['仍待回执日数']} 天已派发核查仍在等待回执。")

    last_date = observations[-1]["date"]
    return {
        "summary": (f"使用 {len(train)} 天历史初始化运行，在留出区逐日滚动核对 {origins} 个完整七日起点。"
                    f"已吸收截至 {last_date} 的 {len(observations)} 条实测读数，生成下一周的备水交班单。"),
        "metrics": {
            "已知实测天数": len(values), "完整滚动起点数": origins, "可比较预测数": len(checks),
            "季节平滑 MAE（升）": round(overall["hw_mae_liters"], 6),
            "季节朴素 MAE（升）": round(overall["naive_mae_liters"], 6),
            "下一周点预测合计（升）": round(sum(forecasts), 6), "需协调天数": short_days,
            **leak_counts,
        },
        "tables": [handover, reports.accuracy(accuracy), reports.trace(checks),
                   reports.final_state(model, observations[0]["date"], last_date),
                   reports.leak_screening(screening), reports.leak_dispatch(screening)],
        "warnings": warnings,
        "dispatch": {
            "dispatchable": [day.date for day in screening["dispatchable"]],
            "awaiting": [day.date for day in screening["awaiting"]],
            "alerts": leaks.current_alerts(screening),
        },
    }
