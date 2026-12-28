"""Answers typed into files: read twice, checked against what is kept, and the same review."""

from __future__ import annotations

import copy
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from contracts.errors import ContractViolation
from runtime import connector, filed
from runtime import review as weekly
from tests.test_review import (
    IBKR,
    LAST_CLOSE,
    MONDAY,
    SHAPES,
    _log,
    account,
    definition,
    history,
    performance,
    positions,
    stop_order,
    universe,  # noqa: F401  (a fixture)
    version_of,
)

NAMES = {10 + n: symbol for n, symbol in enumerate(SHAPES)}
WATCHLIST = {"instruments": [{"contract_id_ex": str(c), "contract_description": s}
                             for c, s in NAMES.items()]}
PAID = [(date(2025, 3, 12), 1.5), (date(2026, 9, 16), 2.0), (date(2026, 9, 30), 0.5)]
WEEK = timedelta(days=7)


def asked(symbol: str, as_of: datetime, since: date) -> dict:
    """What the connector answers at ``as_of`` for a window opening on ``since``."""
    closes = np.round(SHAPES[symbol], 2)
    weeks_short = round((LAST_CLOSE - connector.last_closed_week(as_of)) / WEEK)
    whole = history(closes[:len(closes) - weeks_short],
                    PAID if symbol in ("RISE", "SPY") else (),
                    last_close=connector.last_closed_week(as_of))
    keep = [i for i, t in enumerate(whole["time"]) if t[:10] >= since.isoformat()]
    answer = {name: [column[i] for i in keep] if isinstance(column, list) else column
              for name, column in whole.items() if name != "corp_actions"}
    if "corp_actions" in whole:
        # Over a short window it lists every payout it knows; over two years, those inside.
        long = (as_of.date() - since).days > 700
        answer["corp_actions"] = [a for a in whole["corp_actions"]
                                  if a["date"] <= as_of.strftime("%Y%m%d")
                                  and (not long or a["date"] >= since.strftime("%Y%m%d"))]
    return answer


def full(symbol: str, as_of: datetime = MONDAY) -> dict:
    return asked(symbol, as_of, as_of.date().replace(year=as_of.year - 2))


def month(symbol: str, as_of: datetime = MONDAY) -> dict:
    return asked(symbol, as_of, as_of.date() - timedelta(days=30))


def call(contract: int, period: str) -> dict:
    return {"contract_id": contract, "step": "ONE_WEEK", "period": period,
            "include_corporate_actions": True}


def put(folder: Path, name: str, tool: str, arguments: dict, result: dict, at: str = "") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(
        {"tool": tool, "arguments": arguments, "result": result, **({"at": at} if at else {})}))


def twice(folder: Path, name: str, tool: str, arguments: dict, result: dict) -> None:
    put(folder, f"{name}-a", tool, arguments, result)
    put(folder, f"{name}-b", tool, arguments, result)


def opened(folder: Path, as_of: datetime = MONDAY - WEEK) -> filed.Store:
    """A store holding two years of every stock, as a review at ``as_of`` left it."""
    store = filed.Store(folder)
    store.save({s: filed.Record.read(full(s, as_of), as_of) for s in SHAPES})
    return store


def test_a_month_on_top_of_the_store_is_the_same_review(tmp_path: Path, universe: str):  # noqa: F811
    """The point of it all: no log, a few bars a stock, and not a number different."""
    from runtime.cli import Context, main

    rest = [("get_watchlist", {"id": "104"}, WATCHLIST),
            ("get_account_summary", {}, account(5_000.0)),
            ("get_account_positions", {}, positions(FALL=(10, 105.0))),
            ("get_account_orders", {}, {"orders": [stop_order("FALL", 10, 90.0)]}),
            ("get_account_trades", {}, {"trades": []}),
            ("get_pa_performance_all_periods", {}, performance([0.01, -0.02, 0.015]))]
    rest += [("get_price_snapshot", {"contract_id": c}, {"last": {"price": float(SHAPES[s][-1])}})
             for c, s in NAMES.items()]
    histories = [("get_price_history", call(c, "TWO_YEARS"), full(s)) for c, s in NAMES.items()]
    log = _log(tmp_path / "session.jsonl", [
        (f"2026-10-05T05:00:{n:02d}Z", IBKR + tool, arguments, result)
        for n, (tool, arguments, result) in enumerate(rest + histories)])

    answers = tmp_path / "filed"
    for n, (tool, arguments, result) in enumerate(rest):
        twice(answers, f"rest{n}", IBKR + tool, arguments, result)
    for c, s in NAMES.items():
        short = month(s)
        short.pop("volume")
        assert len(short["time"]) <= 5
        twice(answers, s, IBKR + "get_price_history", call(c, "ONE_MONTH"), short)
    opened(tmp_path / "bars")

    shared = tmp_path / "made-up.yaml"
    shared.write_text(f"""
strategy_id: momentum
strategy:
  name: weekly-momentum
  params: {{rebalance_weeks: 1, top_n: 0, pace_ratio_min: 0.4, cost_stop_loss: 0.0}}
  universe: {universe}
execution: {{cash_buffer: 0.0, no_trade_band: 0.0, commission: ibkr-tiered}}
risk: {{stop_distance: 0.12, stop_limit_offset: 0.005}}
monitoring: {{bootstrap_paths: 500}}
""")
    state = tmp_path / "review-state.json"
    state.write_text(json.dumps(weekly.empty_state(version_of(definition(universe)))))
    lines: list[str] = []
    context = Context(out=lines.append, clock=lambda: MONDAY)

    def run(*source: str, state_file: Path | None = state) -> dict | None:
        out = tmp_path / "out.json"
        out.unlink(missing_ok=True)
        named = ["--state", str(state_file)] if state_file else []
        main(["review", "run", "--definition", str(shared), *source, *named, "--out", str(out)],
             context=context)
        return json.loads(out.read_text()) if out.exists() else None

    from_log = run("--session", str(log))
    assert from_log["orders"] and from_log["final"], "a rotation, or the comparison says little"
    from_files = ("--answers", str(answers), "--store", str(tmp_path / "bars"))
    assert run(*from_files) == from_log
    assert run(*from_files) == from_log, "run again, with the new week already kept"
    assert run(*from_files, state_file=None) is None, "a new record would lose the ladder"

    assert main(["review", "collect", "--definition", str(shared), *from_files, "--state",
                 str(state), "--keep", str(tmp_path / "kept")], context=context) == 0
    assert any(line.startswith("state") and line.endswith(" read") for line in lines)

    # A log fills a store too, and a short window in it does not cut the record.
    assert main(["review", "collect", "--definition", str(shared), "--session", str(log),
                 "--store", str(tmp_path / "new"), "--keep", str(tmp_path / "kept2")],
                context=context) == 0
    kept = filed.Store(tmp_path / "new")
    assert len(kept.load("RISE").bars) == len(connector.weekly_bars(full("RISE"), MONDAY))
    short = connector.Payloads(history={"RISE": month("RISE")})
    assert filed.from_log(short, MONDAY, kept) == {}


def read(folder: Path, store: filed.Store | None = None, as_of: datetime = MONDAY):
    return filed.gather(folder, as_of, NAMES, store)


def test_two_years_are_cut_where_the_connector_cuts_them():
    """Seen on 2026-12-28 (a Monday; two years back is a Saturday): opens on 30 December."""
    as_of = datetime(2026, 12, 28, 7, tzinfo=timezone.utc)
    long = history(np.linspace(100, 200, 130), [(date(2024, 12, 16), 0.5), (date(2025, 6, 24), 0.5)],
                   last_close=datetime(2026, 12, 25, 21, tzinfo=timezone.utc))
    cut = filed.two_years(filed.Record.read(long, as_of), as_of)
    assert cut.bars.index[0].date() == date(2025, 1, 10), "the opening week is dropped"
    assert [a[0] for a in cut.actions] == ["20250624"]


def test_a_new_week_needs_two_readings(tmp_path: Path):
    store = opened(tmp_path / "bars")
    put(tmp_path / "f", "one", "get_price_history", call(10, "ONE_MONTH"), month("RISE"))
    with pytest.raises(ContractViolation, match="RISE: read only once"):
        read(tmp_path / "f", store)
    wrong = month("RISE")
    wrong["close"][-2] = round(wrong["close"][-2] + 0.01, 2)   # inside its own range
    put(tmp_path / "f", "two", "get_price_history", call(10, "ONE_MONTH"), wrong)
    with pytest.raises(ContractViolation, match="RISE: no second reading agrees"):
        read(tmp_path / "f", store)
    put(tmp_path / "f", "three", "get_price_history", call(10, "ONE_MONTH"), month("RISE"),
        at="2999-01-01T00:00:00+00:00")
    found, records = read(tmp_path / "f", store)
    assert records["RISE"].bars.index[-1] == LAST_CLOSE
    assert connector.dividends(found.history["RISE"]) == connector.dividends(full("RISE"))


def test_a_dividend_left_out_of_one_reading_is_noticed(tmp_path: Path):
    store = opened(tmp_path / "bars")
    missing = month("RISE")
    missing["corp_actions"] = [a for a in missing["corp_actions"] if a["date"] != "20260930"]
    put(tmp_path / "f", "a", "get_price_history", call(10, "ONE_MONTH"), missing)
    put(tmp_path / "f", "b", "get_price_history", call(10, "ONE_MONTH"), month("RISE"))
    with pytest.raises(ContractViolation, match="no second reading agrees"):
        read(tmp_path / "f", store)
    # Left out of both, a payout already kept is still missed.
    missing["corp_actions"] = []
    twice(tmp_path / "g", "a", "get_price_history", call(10, "ONE_MONTH"), missing)
    with pytest.raises(ContractViolation, match="corporate actions are not as kept"):
        read(tmp_path / "g", store)


def test_a_split_asks_for_two_years_and_replaces_the_record(tmp_path: Path):
    store = opened(tmp_path / "bars")

    def halved(payload: dict) -> dict:
        out = copy.deepcopy(payload)
        for name in connector.PRICE_FIELDS:
            out[name] = [v / 2 for v in out[name]]
        return out

    twice(tmp_path / "f", "short", "get_price_history", call(10, "ONE_MONTH"), halved(month("RISE")))
    with pytest.raises(ContractViolation, match="restated after a split.*TWO_YEARS"):
        read(tmp_path / "f", store)
    put(tmp_path / "g", "a", "get_price_history", call(10, "TWO_YEARS"), halved(full("RISE")))
    with pytest.raises(ContractViolation, match="read only once"):
        read(tmp_path / "g", store)
    put(tmp_path / "g", "b", "get_price_history", call(10, "TWO_YEARS"), halved(full("RISE")))
    _, records = read(tmp_path / "g", store)
    store.save(records)
    assert store.load("RISE").bars["close"].iloc[-1] == pytest.approx(100.0)


def test_a_short_window_cannot_open_a_record_or_leave_a_gap(tmp_path: Path):
    twice(tmp_path / "f", "a", "get_price_history", call(10, "ONE_MONTH"), month("RISE"))
    with pytest.raises(ContractViolation, match="nothing is kept"):
        read(tmp_path / "f")
    old = opened(tmp_path / "old", MONDAY - 8 * WEEK)
    with pytest.raises(ContractViolation, match="longer period"):
        read(tmp_path / "f", old)


@pytest.mark.parametrize("spoil, fault", [
    (lambda h: h["close"].pop(), "different lengths"),
    (lambda h: h["close"].__setitem__(5, h["close"][5] * 10), "outside their own range"),
    (lambda h: [h[n].pop(5) for n in ("time", *connector.PRICE_FIELDS)], "do not follow on"),
])
def test_a_history_that_cannot_be_right_is_refused(tmp_path: Path, spoil, fault: str):
    answer = full("RISE")
    spoil(answer)
    twice(tmp_path, "a", "get_price_history", call(10, "TWO_YEARS"), answer)
    with pytest.raises(ContractViolation, match=fault):
        read(tmp_path)


def test_the_account_is_read_twice_too(tmp_path: Path):
    put(tmp_path, "a", "get_account_positions", {}, positions(FALL=(10, 105.0)))
    with pytest.raises(ContractViolation, match="get_account_positions: read only once"):
        read(tmp_path)
    second = positions(FALL=(10, 105.0))
    second["positions"][0]["market_price"] = 105.4   # the market moved
    put(tmp_path, "b", "get_account_positions", {}, second)
    assert read(tmp_path)[0].positions is not None
    second["positions"][0]["position"] = -10
    put(tmp_path, "b", "get_account_positions", {}, second)
    with pytest.raises(ContractViolation, match="no second reading agrees"):
        read(tmp_path)


def test_a_performance_series_can_be_one_day_a_week_but_not_skip_one(tmp_path: Path):
    series = performance([0.01] * 6)
    twice(tmp_path, "a", "get_pa_performance_all_periods", {}, series)
    assert read(tmp_path)[0].performance == series
    window = series["accounts"]["account"]["periods"]["1Y"]
    for column in window.values():
        column.pop(3)
    twice(tmp_path, "a", "get_pa_performance_all_periods", {}, series)
    with pytest.raises(ContractViolation, match="no day between the weeks"):
        read(tmp_path)


def test_a_file_that_is_not_an_answer_is_an_error(tmp_path: Path):
    (tmp_path / "bad.json").write_text('{"close": [1, 2]}')
    with pytest.raises(ContractViolation, match="bad.json"):
        read(tmp_path)
