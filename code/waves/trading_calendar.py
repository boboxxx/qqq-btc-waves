"""Shared day counts for wave duration, close estimates and projected dates."""
import pandas as pd

# Scheduled US equity closures through 2028. Shortened sessions are trading days.
NYSE_HOLIDAYS = pd.to_datetime([
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07",
    "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
    "2028-01-17", "2028-02-21", "2028-04-14", "2028-05-29", "2028-06-19", "2028-07-04", "2028-09-04", "2028-11-23", "2028-12-25",
])
NYSE_DAY = pd.offsets.CustomBusinessDay(holidays=NYSE_HOLIDAYS)


class Clock:
    """Counts time in trading sessions (QQQ) or calendar days (BTC), and projects forward."""

    def __init__(self, index: pd.DatetimeIndex, unit: str):
        self.index, self.unit = index, unit

    def dist(self, d0: pd.Timestamp, d1: pd.Timestamp) -> int:
        if self.unit == "days":
            return int((d1 - d0).days)
        return int(self.index.get_loc(d1) - self.index.get_loc(d0))

    def add(self, d0: pd.Timestamp, n: float) -> pd.Timestamp:
        if self.unit == "days":
            return d0 + pd.Timedelta(days=round(n))
        k = self.index.get_loc(d0) + int(round(n))
        if k < len(self.index):
            return self.index[k]
        return self.index[-1] + (k - len(self.index) + 1) * NYSE_DAY
