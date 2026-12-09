"""Thin alias of ampsim.fit (kept so the reanalysis scripts read the same as when the results were produced)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ampsim.fit import _m_sse, fit, scores, cv, coverage, min_B  # noqa: E402,F401
from ampsim.fit import predict_log as predict  # noqa: E402,F401
