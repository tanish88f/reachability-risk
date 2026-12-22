"""Pre-registered configuration for the pension/LDI multi-route kill test.

Fixed before the panel was solved.  The value of every parameter is hashed into
the panel provenance, and the count of evaluated configurations is declared for
the multiplicity correction.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any


#: Distinct model configurations evaluated in this study.  One route topology
#: pair, two buffer levels, and a margin of four for construction choices.
LDI_CONFIGURATIONS_TRIED = 8


@dataclass(frozen=True, slots=True)
class LDIConfig:
    """Pre-registered study configuration."""

    start_date: str = "2005-01-01"
    end_date: str = "2024-12-31"

    #: Two weeks: long enough for a notice period to matter, short enough that
    #: the September 2022 episode is not averaged away.
    horizon_trading_days: int = 10
    decision_steps: int = 5

    buffer_grid_points: int = 15
    buffer_grid_high: float = 0.18
    pipeline_grid_points: int = 3
    shock_nodes: int = 7
    n_regimes: int = 2

    estimation_window: int = 756
    min_history: int = 504

    ambiguity_budget: float = 0.05

    def as_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__slots__}

    def specification_hash(self) -> str:
        encoded = json.dumps(
            self.as_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
