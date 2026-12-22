"""Immutable, hash-chained audit ledger for signals and trades.

Every emitted record carries an *unmodified* canonical audit document: it is
built to ``schemas/audit.schema.json`` v1.0.0 and validated by
:func:`reachability_risk.audit.validate_audit_contract` before it can be
appended.  The contract is not extended, relaxed, or wrapped in a variant
schema.  Chain metadata (sequence number, previous digest, payload digest, and
any executed trade) lives *outside* the audit object, in the enclosing ledger
envelope, precisely because the contract forbids unknown top-level fields.

Tamper evidence comes from the chain: each envelope commits to the digest of
the previous envelope, so altering any historical record invalidates every
record after it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from ..audit import AUDIT_SCHEMA_VERSION, validate_audit_contract


GENESIS_DIGEST = "0" * 64


def canonical_digest(payload: Mapping[str, Any] | Sequence[Any]) -> str:
    """SHA-256 over a canonical JSON encoding."""

    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class LedgerRecord:
    """One chained ledger envelope."""

    sequence: int
    previous_digest: str
    audit: Mapping[str, Any]
    trade: Mapping[str, Any] | None = None

    def digest(self) -> str:
        return canonical_digest(
            {
                "sequence": self.sequence,
                "previous_digest": self.previous_digest,
                "audit": dict(self.audit),
                "trade": dict(self.trade) if self.trade is not None else None,
            }
        )

    def envelope(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "previous_digest": self.previous_digest,
            "record_digest": self.digest(),
            "audit_schema_version": AUDIT_SCHEMA_VERSION,
            "audit": dict(self.audit),
            "trade": dict(self.trade) if self.trade is not None else None,
        }


@dataclass(slots=True)
class AuditLedger:
    """Append-only ledger of validated audit documents."""

    path: Path
    records: list[LedgerRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    @property
    def head_digest(self) -> str:
        return self.records[-1].digest() if self.records else GENESIS_DIGEST

    def append(
        self,
        audit: Mapping[str, Any],
        *,
        trade: Mapping[str, Any] | None = None,
    ) -> LedgerRecord:
        """Validate an audit document and chain it onto the ledger."""

        validate_audit_contract(audit)
        record = LedgerRecord(
            sequence=len(self.records),
            previous_digest=self.head_digest,
            audit=dict(audit),
            trade=None if trade is None else dict(trade),
        )
        self.records.append(record)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(record.envelope(), sort_keys=True, allow_nan=False) + "\n"
            )
        return record

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[LedgerRecord]:
        return iter(self.records)


def verify_ledger(path: Path) -> tuple[int, str]:
    """Re-validate a persisted ledger and return ``(count, head_digest)``.

    Raises if any audit document violates the canonical contract or if any link
    of the hash chain is broken.
    """

    previous = GENESIS_DIGEST
    count = 0
    for line_number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        envelope = json.loads(line)
        if envelope["sequence"] != count:
            raise ValueError(f"ledger line {line_number}: out-of-order sequence")
        if envelope["previous_digest"] != previous:
            raise ValueError(f"ledger line {line_number}: broken hash chain")
        validate_audit_contract(envelope["audit"])
        record = LedgerRecord(
            sequence=envelope["sequence"],
            previous_digest=envelope["previous_digest"],
            audit=envelope["audit"],
            trade=envelope.get("trade"),
        )
        digest = record.digest()
        if digest != envelope["record_digest"]:
            raise ValueError(f"ledger line {line_number}: record digest mismatch")
        previous = digest
        count += 1
    return count, previous
