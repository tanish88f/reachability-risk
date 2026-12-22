"""Command-line entry points for reproducible research diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from .audit import AuditValidationError, validate_audit_contract
from .experiments import run_constructed_world_crucible


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="reachability-risk")
    subparsers = parser.add_subparsers(dest="command", required=True)
    crucible = subparsers.add_parser(
        "crucible", help="run the deterministic constructed-world kill gates"
    )
    crucible.add_argument("--seed", type=int, default=2026)
    crucible.add_argument("--paths", type=int, default=20_000)
    crucible.add_argument("--output", type=Path)
    crucible.add_argument("--compact", action="store_true")
    validate = subparsers.add_parser(
        "validate-audit",
        help="validate a JSON audit against the canonical semantic contract",
    )
    validate.add_argument("path", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "validate-audit":
        try:
            document = json.loads(args.path.read_text(encoding="utf-8"))
            validate_audit_contract(document)
        except (OSError, json.JSONDecodeError, AuditValidationError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(f"valid audit contract v{document['schema_version']}")
        return 0
    if args.command != "crucible":  # pragma: no cover - argparse guards this
        raise RuntimeError("unknown command")
    result = run_constructed_world_crucible(seed=args.seed, n_paths=args.paths)
    serialized = json.dumps(
        result,
        indent=None if args.compact else 2,
        sort_keys=True,
        allow_nan=False,
    )
    if args.output is None:
        print(serialized)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    return 0 if result["all_implemented_regressions_pass"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
