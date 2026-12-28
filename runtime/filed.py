"""Connector answers typed out into files, and the price history kept between reviews.

``runtime.connector`` reads a session's log, where every answer is verbatim.
Where the log is out of the program's reach the session has to type its answers
out, and a wrong digit can become a wrong order. Two things keep that small and
make it show:

**Little is typed.** Closed weekly bars do not change, so the review keeps the
ones it has confirmed (:class:`Store`) and a session files only the last month:
a few bars a stock instead of a hundred. The weeks both have must be equal to
the cent, which also catches a split, because the broker then restates every
earlier bar. The two years handed to the review are the ones the connector would
have answered with. Bars are kept as traded; dividends are kept beside them and
the adjustment is rebuilt each time, so a new dividend rewrites nothing.

**What is typed is typed twice.** Every answer has to be filed from two separate
readings that agree on what the review uses. A bar already in the store is its
own second reading. Values that move while the market is open cannot be equal
between two calls, so those only have to be close (:data:`LIVE_TOLERANCE`).

What gets past this is the same mistake made in both readings, and a live price
wrong by less than the tolerance.

The store is licensed market data: it is never committed.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import astuple, dataclass, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from contracts.errors import ContractViolation
from runtime import connector
from runtime.connector import PRICE_FIELDS, Call, Payloads

WEEK_SECONDS = 604800
#: How far apart two readings of a live price may be, as a fraction.
LIVE_TOLERANCE = 0.01
#: The request that opens a stock's record in the store, or replaces it.
FULL_PERIOD = "TWO_YEARS"


# -- the files -------------------------------------------------------------------------------


def filed(folder: Path) -> list[Call]:
    """Every answer filed in a folder, one JSON file per call, oldest first.

    A file holds ``{"tool", "arguments", "result"}``: the call as made and the
    answer as given. ``at`` (ISO 8601, UTC) is optional; without it a file counts
    as answered when it was last written. Unlike a log, which is full of other
    things, everything here is meant to be an answer: a file that is not one is
    an error, not something to pass over.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise ContractViolation(f"no folder of filed answers at {folder}")
    found = []
    for path in sorted(folder.glob("*.json")):
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as error:
            raise ContractViolation(f"{path}: not JSON ({error})") from error
        if not (isinstance(entry, Mapping) and isinstance(entry.get("tool"), str)
                and isinstance(entry.get("arguments"), Mapping)
                and isinstance(entry.get("result"), Mapping)):
            raise ContractViolation(f"{path}: expected an object with tool, arguments and result")
        written = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
        found.append(Call(tool=entry["tool"].rsplit("__", 1)[-1], arguments=entry["arguments"],
                          result=entry["result"], at=str(entry.get("at") or written.isoformat())))
    return sorted(found, key=lambda call: call.at)


def misread(payload: Mapping[str, Any]) -> str | None:
    """Why this cannot be a weekly history the connector answered, or None."""
    if payload.get("chart_step") != WEEK_SECONDS:
        return f"chart_step is not {WEEK_SECONDS}"
    columns = {name: payload.get(name) for name in ("time", *PRICE_FIELDS)}
    if any(not isinstance(column, list) or not column for column in columns.values()):
        return "a column is missing or empty"
    if len({len(column) for column in columns.values()}) != 1:
        return "columns of different lengths: " + ", ".join(
            f"{name} {len(column)}" for name, column in columns.items())
    try:
        days = [date.fromisoformat(str(stamp)[:10]) for stamp in columns["time"]]
        bars = list(zip(*([float(v) for v in columns[name]] for name in PRICE_FIELDS),
                        strict=True))
        connector.dividends(payload)
    except (KeyError, TypeError, ValueError) as error:
        return f"cannot be read: {error}"
    weeks = [connector.week_close(day) for day in days]
    for before, after, day in zip(weeks, weeks[1:], days[1:], strict=False):
        # The day of the request can add a bar to the week that is under way.
        if after < before or after - before > timedelta(days=7) or (
                after == before and day != days[-1]):
            return f"the weeks do not follow on at {day}"
    for day, (opened, high, low, close) in zip(days, bars, strict=True):
        if not 0 < low <= min(opened, close) <= max(opened, close) <= high < float("inf"):
            return f"prices outside their own range in the week of {day}"
    return None


# -- weekly histories ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Record:
    """A stock's closed weeks as traded, and its corporate actions."""

    bars: pd.DataFrame
    actions: tuple[tuple[str, str, float, str], ...]   # date, type, value, currency

    @classmethod
    def read(cls, payload: Mapping[str, Any], as_of: datetime) -> Record:
        """The part of an answer that will not change: weeks that have ended."""
        bars = connector.weekly_bars(payload, as_of)[list(PRICE_FIELDS)]
        actions = {(str(a["date"]), str(a.get("type")), float(a.get("value") or 0.0),
                    str(a.get("currency", "USD"))) for a in payload.get("corp_actions") or ()}
        return cls(bars, tuple(sorted(actions)))

    @property
    def start(self) -> str:
        """The Monday of the first week, written as actions are dated."""
        return _monday(self.bars.index[0]).strftime("%Y%m%d")

    def differs(self, other: Record) -> str | None:
        """The first week both have with different prices."""
        for week in self.bars.index.intersection(other.bars.index):
            if tuple(self.bars.loc[week]) != tuple(other.bars.loc[week]):
                return str(week.date())
        return None

    def since(self, day: str, until: str = "99999999") -> set[tuple[str, str, float, str]]:
        return {action for action in self.actions if day <= action[0] <= until}

    def confirms(self, other: Record, weeks: pd.Index, actions_from: str) -> bool:
        """Whether this reading has those weeks and actions just as ``other`` does."""
        return (weeks.isin(self.bars.index).all() and self.differs(other) is None
                and self.start <= actions_from
                and self.since(actions_from) == other.since(actions_from))

    def payload(self) -> dict[str, Any]:
        """As the connector answers, opening with the bar its readers drop."""
        first = self.bars.iloc[[0]].set_axis([self.bars.index[0] - timedelta(days=7)])
        bars = pd.concat([first, self.bars])
        return {
            "chart_step": WEEK_SECONDS,
            "time": [f"{_monday(week).isoformat()}T00:00:00Z" for week in bars.index],
            **{name: [float(v) for v in bars[name]] for name in PRICE_FIELDS},
            "corp_actions": [{"date": day, "type": kind, "value": str(value), "currency": money}
                             for day, kind, value, money in self.actions],
        }


def _monday(week: pd.Timestamp) -> date:
    return week.date() - timedelta(days=4)


def two_years(record: Record, as_of: datetime) -> Record:
    """What a two-year request made now would give: the same weeks, the same actions."""
    today = as_of.date()
    opens = (pd.Timestamp(today) - pd.DateOffset(years=2)).date()
    first = opens + timedelta(days=max(0, 7 - opens.weekday()) if opens.weekday() > 4 else 0)
    # The request's opening week is dropped, whole or not (connector.weekly_bars).
    bars = record.bars.loc[record.bars.index > connector.week_close(first)]
    return Record(bars, tuple(a for a in record.actions if a[0] >= opens.strftime("%Y%m%d")))


class Store:
    """Confirmed weekly histories, one file a stock."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)

    def load(self, symbol: str) -> Record | None:
        path = self.folder / f"{symbol}.json"
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as error:
            raise ContractViolation(f"{path}: not JSON ({error})") from error
        fault = misread(payload)
        if fault:
            raise ContractViolation(f"{path}: {fault}")
        return Record.read(payload, datetime.max.replace(tzinfo=timezone.utc))

    def save(self, records: Mapping[str, Record]) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        for symbol, record in records.items():
            path = self.folder / f"{symbol}.json"
            # Whole or not at all: a half-written file would lose the record.
            fresh = path.with_suffix(".tmp")
            fresh.write_text(json.dumps(record.payload()), encoding="utf-8")
            os.replace(fresh, path)


def _settle(readings: Sequence[tuple[bool, Record]], kept: Record | None
            ) -> tuple[Record | None, str | None]:
    """One stock's record from its readings, newest last, and what is kept; or a fault."""
    full, newest = readings[-1]
    others = [record for _, record in readings[:-1]]
    if newest.bars.empty:
        return None, "no week that has ended"
    if kept is None and not full:
        return None, f"nothing is kept for it yet; ask for period {FULL_PERIOD}"

    restated = newest.differs(kept) if kept is not None else None
    if kept is not None and not full:
        shared = newest.bars.index.intersection(kept.bars.index)
        if shared.empty:
            return None, "does not reach back to the weeks kept; ask for a longer period"
        if restated:
            return None, (f"the week to {restated} is not as kept: misread, or restated after a "
                          f"split; read it again, and if it stands ask for period {FULL_PERIOD}")
        until = kept.bars.index[-1].strftime("%Y%m%d")
        if newest.since(newest.start, until) != kept.since(newest.start, until):
            return None, "its corporate actions are not as kept"

    if kept is None or restated:
        unconfirmed, actions_from = newest.bars.index, newest.start
    else:
        unconfirmed = newest.bars.index.difference(kept.bars.index)
        actions_from = newest.start
    settled = (kept is not None and not restated and unconfirmed.empty
               and newest.since(actions_from) == kept.since(actions_from))
    if not settled and not any(o.confirms(newest, unconfirmed, actions_from) for o in others):
        return None, ("no second reading agrees with it" if others else "read only once")

    if kept is None or restated:
        return newest, None
    bars = pd.concat([kept.bars, newest.bars.loc[unconfirmed]]).sort_index()
    before = tuple(a for a in kept.actions if a[0] < newest.start)
    after = tuple(sorted(newest.since(newest.start)))
    return Record(bars, before + after), None


# -- everything else -------------------------------------------------------------------------


def _near(one: float | None, other: float | None) -> bool:
    if one is None or other is None:
        return one is other
    return abs(one - other) <= LIVE_TOLERANCE * max(abs(one), abs(other))


def _same(tool: str, one: Mapping[str, Any], other: Mapping[str, Any], as_of: datetime) -> bool:
    """Whether two readings of an answer agree on what the review reads from it."""
    if tool == "get_watchlist":
        return connector.watchlist(one) == connector.watchlist(other)
    if tool == "get_account_summary":
        return (_near(connector.net_liquidation(one), connector.net_liquidation(other))
                and connector.cash(one) == connector.cash(other))
    if tool == "get_account_positions":
        mine, theirs = (sorted(connector.positions(p), key=lambda q: q.contract_id)
                        for p in (one, other))
        return (len(mine) == len(theirs)
                and all(_near(a.market_price, b.market_price)
                        and replace(a, market_price=0.0) == replace(b, market_price=0.0)
                        for a, b in zip(mine, theirs, strict=True)))
    if tool == "get_account_orders":
        return (sorted(map(repr, connector.open_orders(one)))
                == sorted(map(repr, connector.open_orders(other))))
    if tool == "get_account_trades":
        return (sorted(map(astuple, connector.trades(one)))
                == sorted(map(astuple, connector.trades(other))))
    if tool == "get_pa_performance_all_periods":
        mine, theirs = connector.performance(one), connector.performance(other)
        today = pd.Timestamp(as_of.date())   # today's point is still moving
        return mine.loc[mine.index < today].equals(theirs.loc[theirs.index < today])
    if tool == "get_price_snapshot":
        return _near(connector.quote(one), connector.quote(other))
    return dict(one) == dict(other)


def _gap(payload: Mapping[str, Any]) -> str | None:
    """A week missing from a performance series, which may be filed as one day a week."""
    weeks = sorted({connector.week_close(day.date()) for day in connector.performance(payload).index})
    for before, after in zip(weeks, weeks[1:], strict=False):
        if after - before != timedelta(days=7):
            return f"no day between the weeks to {before.date()} and {after.date()}"
    return None


def gather(folder: Path, as_of: datetime, tickers: Mapping[int, str] | None = None,
           store: Store | None = None) -> tuple[Payloads, dict[str, Record]]:
    """A review's inputs from filed answers, and the records to keep for the next one.

    Nothing is saved here: the records are for the caller to :meth:`Store.save`.

    Raises:
        ContractViolation: Naming every answer that has to be filed again.
    """
    calls = filed(folder)
    names = connector.gathered(calls, tickers).names
    wrong: list[str] = []
    groups: dict[tuple[str, int], list[Call]] = {}
    for call in calls:
        if call.tool == "get_price_history" and (
                call.arguments.get("step") != "ONE_WEEK"
                or call.arguments.get("include_corporate_actions") not in (True, "true")):
            wrong.append(f"{call.tool} {call.arguments.get('contract_id')}: ask for ONE_WEEK "
                         f"bars with include_corporate_actions")
            continue
        groups.setdefault((call.tool, int(call.arguments.get("contract_id") or 0)), []).append(call)

    settled: list[Call] = []
    records: dict[str, Record] = {}
    for (tool, contract), group in groups.items():
        what = f"{tool} {names.get(contract, contract)}" if contract else tool
        if tool != "get_price_history":
            try:
                fault = (("no second reading agrees with it" if len(group) > 1 else "read only once")
                         if not any(_same(tool, call.result, group[-1].result, as_of)
                                    for call in group[:-1])
                         else _gap(group[-1].result)
                         if tool == "get_pa_performance_all_periods" else None)
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                fault = f"cannot be read: {error!r}"
            if fault:
                wrong.append(f"{what}: {fault}")
            settled.append(group[-1])
            continue
        symbol = names.get(contract)
        if symbol is None:
            settled.append(group[-1])   # reported as unnamed
            continue
        fault = misread(group[-1].result)
        if fault is None:
            readings = [(call.arguments.get("period") == FULL_PERIOD,
                         Record.read(call.result, as_of))
                        for call in group if misread(call.result) is None]
            record, fault = _settle(readings, store.load(symbol) if store else None)
        if fault:
            wrong.append(f"{what}: {fault}")
        else:
            records[symbol] = record
    if wrong:
        raise ContractViolation("file these answers again: " + "; ".join(wrong))
    found = connector.gathered(settled, names)
    for symbol, record in records.items():
        found.history[symbol] = two_years(record, as_of).payload()
    return found, records


def from_log(payloads: Payloads, as_of: datetime, store: Store) -> dict[str, Record]:
    """Records to open a store with, from histories read verbatim from a log.

    A history shorter than the one kept is passed over: it would replace two
    years with whatever window the session happened to ask for.
    """
    records = {}
    for symbol, payload in payloads.history.items():
        record, kept = Record.read(payload, as_of), store.load(symbol)
        if not record.bars.empty and (
                kept is None or len(record.bars) >= len(two_years(kept, as_of).bars)):
            records[symbol] = record
    return records
