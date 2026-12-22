"""Pension/LDI multi-route kill test for the enforced-wealth reachability core.

The retail study in :mod:`reachability_risk.alpha` closed kill gate K7
negatively in a domain where the survival state collapses to a single cushion
coordinate, and made a falsifiable prediction: that the reachability value would
beat a passive distance statistic by a margin that grows with the number of
independently binding constraints.

This subpackage tests that prediction on a hedged pension scheme whose
collateral buffer, settlement pipeline, and hedge mandate are three separate
coordinates, and whose defence runs through routes that differ in *when* they
deliver.  It is the first place the repository's route topology defines the
action correspondence of the solver rather than being audited on its own.

The prediction is allowed to fail, and if it does, the joint-integration thesis
of ``NOVELTY_BOUNDARY.md`` is dead rather than narrowed.
"""

from .config import LDI_CONFIGURATIONS_TRIED, LDIConfig
from .data import (
    UK_SOURCES,
    load_uk_bundle,
    realized_yield_volatility,
    yield_shock_series,
)
from .decision import DecisionLoss, evaluate_decision_loss
from .engine import (
    LDIEngineOutput,
    LDIReachabilityEngine,
    YieldRegimeModel,
    estimate_yield_regime_model,
)
from .fund import (
    BUFFER_LEVELS,
    LDIFundSpec,
    RouteAction,
    RouteSpec,
    build_action_menu,
    profile_summary,
    scheme_profiles,
)
from .killtest import LDIKillReport, run_ldi_kill_tests
from .panel import LDIPanelArtifact, build_ldi_panel, load_or_build_ldi_panel
from .waterfall import WaterfallOutcome, passive_outcome, run_waterfall

__all__ = [
    "BUFFER_LEVELS",
    "LDI_CONFIGURATIONS_TRIED",
    "UK_SOURCES",
    "DecisionLoss",
    "LDIConfig",
    "LDIEngineOutput",
    "LDIFundSpec",
    "LDIKillReport",
    "LDIPanelArtifact",
    "LDIReachabilityEngine",
    "RouteAction",
    "RouteSpec",
    "WaterfallOutcome",
    "YieldRegimeModel",
    "build_action_menu",
    "build_ldi_panel",
    "estimate_yield_regime_model",
    "evaluate_decision_loss",
    "load_or_build_ldi_panel",
    "load_uk_bundle",
    "passive_outcome",
    "profile_summary",
    "realized_yield_volatility",
    "run_ldi_kill_tests",
    "run_waterfall",
    "scheme_profiles",
    "yield_shock_series",
]
