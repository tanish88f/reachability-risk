"""Retail convexity-alpha pipeline built on the enforced-wealth reachability core.

This subpackage is an *application* layer.  It does not restate, weaken, or
extend any theorem in :mod:`reachability_risk`; it instantiates the existing
finite-state solver on a representative constrained retail portfolio, compares
the resulting enforced ruin probability with an option-implied ruin
probability, and submits the difference to the project's own kill gates.

Nothing here is licensed to claim empirical alpha.  The verdict is produced by
:mod:`reachability_risk.alpha.killtest` and
:mod:`reachability_risk.alpha.adversarial`, and it is allowed to be negative.
"""

from .config import CONFIGURATIONS_TRIED, AlphaConfig, RetailPortfolioSpec
from .data import (
    MARKET_SOURCES,
    DataBundle,
    DataFetchError,
    DataSource,
    fetch_sources,
    load_bundle,
)
from .engine import (
    EnforcedWealthEngine,
    EngineOutput,
    RegimeModel,
    cushion_from_leverage,
    estimate_regime_model,
)
from .execution import ExecutionConfig, OptionQuote, price_put, put_intrinsic
from .ledger import AuditLedger, LedgerRecord, verify_ledger
from .market_implied import (
    MarketImpliedRuin,
    RiskNeutralCalibration,
    calibrate_nig,
    nig_put_price,
    simulate_market_implied_ruin,
    skewness_from_skew_index,
)
from .records import build_audit_document, ledger_trade_envelope
from .signal import SignalDecision, SignalGenerator

__all__ = [
    "CONFIGURATIONS_TRIED",
    "MARKET_SOURCES",
    "AlphaConfig",
    "AuditLedger",
    "DataBundle",
    "DataFetchError",
    "DataSource",
    "EnforcedWealthEngine",
    "EngineOutput",
    "ExecutionConfig",
    "LedgerRecord",
    "MarketImpliedRuin",
    "OptionQuote",
    "RegimeModel",
    "RetailPortfolioSpec",
    "RiskNeutralCalibration",
    "SignalDecision",
    "SignalGenerator",
    "build_audit_document",
    "calibrate_nig",
    "cushion_from_leverage",
    "estimate_regime_model",
    "fetch_sources",
    "ledger_trade_envelope",
    "load_bundle",
    "nig_put_price",
    "price_put",
    "put_intrinsic",
    "simulate_market_implied_ruin",
    "skewness_from_skew_index",
    "verify_ledger",
]
