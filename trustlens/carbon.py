"""
Environmental tracking with CodeCarbon (free, open source).

Every expensive step (training, mitigation, clustering) is wrapped in
`track("label")`. CodeCarbon estimates energy from CPU/RAM usage and
converts it to CO2-equivalent using the UK grid's carbon intensity.
Results are approximate - the point is to make compute cost *visible*
and comparable between approaches, not to publish exact figures.
"""

from __future__ import annotations

import logging
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class CarbonLog:
    records: list[dict] = field(default_factory=list)

    def add(self, label: str, seconds: float, kwh: float | None, kg_co2: float | None) -> None:
        self.records.append({"Step": label, "Duration (s)": seconds,
                             "Energy (Wh)": None if kwh is None else kwh * 1000,
                             "CO2e (g)": None if kg_co2 is None else kg_co2 * 1000})

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.records, columns=["Step", "Duration (s)", "Energy (Wh)", "CO2e (g)"])

    def totals(self) -> dict:
        df = self.as_frame()
        return {"seconds": float(df["Duration (s)"].sum()),
                "wh": float(df["Energy (Wh)"].fillna(0).sum()),
                "g_co2": float(df["CO2e (g)"].fillna(0).sum())}


@contextmanager
def track(log: CarbonLog, label: str, country_iso_code: str = "GBR"):
    """Measure duration, energy and emissions of the enclosed block."""
    tracker = None
    try:
        from codecarbon import OfflineEmissionsTracker
        logging.getLogger("codecarbon").setLevel(logging.ERROR)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tracker = OfflineEmissionsTracker(country_iso_code=country_iso_code,
                                              log_level="error", save_to_file=False)
        tracker.start()
    except Exception:          # CodeCarbon unavailable / unsupported hardware
        tracker = None
    start = time.perf_counter()
    try:
        yield
    finally:
        seconds = time.perf_counter() - start
        kwh = kg = None
        if tracker is not None:
            try:
                kg = tracker.stop()
                kwh = float(tracker.final_emissions_data.energy_consumed)
            except Exception:
                pass
        log.add(label, seconds, kwh, kg)
