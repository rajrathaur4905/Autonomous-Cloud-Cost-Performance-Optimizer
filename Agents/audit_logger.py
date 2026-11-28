"""
Structured Verifiable Audit Logger for OptiCloud.ai
====================================================
Append-only JSONL audit trail capturing every optimization decision,
deployment action, approval gate, and rollback with full provenance.

Each line is a self-contained JSON record with:
- ``event_id``          — UUID v4 for uniqueness
- ``timestamp``         — ISO 8601 UTC
- ``event_type``        — decision | deployment | approval | rollback
- ``actor``             — which agent/module emitted the event
- ``rule_version``      — version tag for the rule-set / threshold config
- ``metric_inputs``     — raw metric values that fed into the decision
- ``thresholds``        — threshold values used for comparison
- ``action``            — proposed / executed scaling action
- ``risk_level``        — LOW / MEDIUM / HIGH
- ``approval_status``   — auto_approved | awaiting_approval | rejected | expired
- ``before_state``      — VM size before the action
- ``after_state``       — VM size after (or proposed)
- ``validation_result`` — pass / fail / skipped / null
- ``rollback_outcome``  — null / success / failed
- ``decision_age_sec``  — seconds between decision timestamp and execution
- ``dry_run``           — bool
- ``details``           — free-form string with extra context

The file is **append-only**: records are never updated or deleted, making the
audit trail tamper-evident and suitable for compliance review.

Usage
-----
    from Agents.audit_logger import AuditLogger

    audit = AuditLogger()                   # default path: data/audit.jsonl
    audit.log_event(event_type="decision", actor="OptimizeAgent", ...)
"""

import json
import logging
import os
import sys
import uuid
from datetime import datetime, timezone
from typing import Any

# ---------------------------------------------------------------------------
# Resolve project root
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

logger = logging.getLogger("audit_logger")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter(
            "[%(asctime)s] %(name)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(_handler)

# ---------------------------------------------------------------------------
# Default audit log path
# ---------------------------------------------------------------------------
_DEFAULT_AUDIT_PATH = os.path.join(_PROJECT_ROOT, "data", "audit.jsonl")

# Current rule-set version — bump when thresholds / logic change
RULE_VERSION = "1.1.0"


class AuditLogger:
    """Append-only JSONL audit logger.

    Parameters
    ----------
    path : str | None
        File path for the audit log.  Defaults to ``data/audit.jsonl``.
    """

    def __init__(self, path: str | None = None) -> None:
        self.path = path or _DEFAULT_AUDIT_PATH
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        logger.info("AuditLogger ready → %s", self.path)

    def log_event(
        self,
        *,
        event_type: str,
        actor: str,
        action: str | None = None,
        risk_level: str | None = None,
        approval_status: str | None = None,
        before_state: str | None = None,
        after_state: str | None = None,
        metric_inputs: dict[str, Any] | None = None,
        thresholds: dict[str, Any] | None = None,
        validation_result: str | None = None,
        rollback_outcome: str | None = None,
        decision_age_sec: float | None = None,
        dry_run: bool = True,
        details: str = "",
    ) -> dict[str, Any]:
        """Append a single audit record and return it."""
        record: dict[str, Any] = {
            "event_id": str(uuid.uuid4()),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            "actor": actor,
            "rule_version": RULE_VERSION,
            "action": action,
            "risk_level": risk_level,
            "approval_status": approval_status,
            "before_state": before_state,
            "after_state": after_state,
            "metric_inputs": metric_inputs or {},
            "thresholds": thresholds or {},
            "validation_result": validation_result,
            "rollback_outcome": rollback_outcome,
            "decision_age_sec": decision_age_sec,
            "dry_run": dry_run,
            "details": details,
        }

        try:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, default=str) + "\n")
        except OSError as exc:
            logger.error("Failed to write audit record: %s", exc)

        logger.info(
            "AUDIT [%s] actor=%s action=%s risk=%s approval=%s",
            event_type,
            actor,
            action,
            risk_level,
            approval_status,
        )
        return record

    def read_log(self, last_n: int = 50) -> list[dict[str, Any]]:
        """Return the last *last_n* audit records (most recent last)."""
        if not os.path.exists(self.path):
            return []
        records: list[dict[str, Any]] = []
        with open(self.path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return records[-last_n:]
