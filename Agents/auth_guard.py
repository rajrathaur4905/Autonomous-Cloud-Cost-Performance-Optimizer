"""
Authentication, RBAC & CLI Execution Guard for OptiCloud.ai
===========================================================
Provides:
1. **Enterprise RBAC** for the Dash Control Plane:
   - ``admin``  (SRE / Admin)    : Full access — view, trigger pipeline, approve/deploy.
   - ``viewer`` (FinOps Viewer)  : Read-only — view metrics, forecasts, decisions, logs.
2. **CLI / Live Execution Guard** (``OPTICLOUD_ADMIN_TOKEN``):
   - Prevents unauthorized terminal or API calls from triggering live Azure
     infrastructure changes (``dry_run=False``) without a valid operator token.
3. **Actor Identity Resolution**:
   - Captures OS username for CLI runs (``CLI:<user>``) or dashboard session
     username (``Dashboard:<user>``) for non-repudiable ``audit.jsonl`` logging.
"""

from __future__ import annotations

import getpass
import hmac
import os
import sys
from enum import Enum
from typing import Any

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


class UserRole(str, Enum):
    ADMIN = "admin"
    VIEWER = "viewer"


def _get_role_credentials() -> dict[str, dict[str, str]]:
    """Load dashboard role credentials from environment variables (with safe demo defaults)."""
    admin_user = os.getenv("OPTICLOUD_ADMIN_USER", "sre-admin")
    admin_pass = os.getenv("OPTICLOUD_ADMIN_PASS", "opticloud-sre-2026")
    viewer_user = os.getenv("OPTICLOUD_VIEWER_USER", "finops-viewer")
    viewer_pass = os.getenv("OPTICLOUD_VIEWER_PASS", "viewer-2026")

    return {
        admin_user: {
            "password": admin_pass,
            "role": UserRole.ADMIN.value,
            "label": "SRE Admin",
        },
        viewer_user: {
            "password": viewer_pass,
            "role": UserRole.VIEWER.value,
            "label": "FinOps Viewer",
        },
    }


def authenticate_user(username: str | None, password: str | None) -> dict[str, str] | None:
    """Validate *username* and *password* using constant-time comparison.

    Returns ``{"username": ..., "role": ..., "label": ...}`` on success, or ``None``.
    """
    if not username or not password:
        return None
    creds = _get_role_credentials()
    entry = creds.get(username.strip())
    if not entry:
        return None
    if hmac.compare_digest(password, entry["password"]):
        return {
            "username": username.strip(),
            "role": entry["role"],
            "label": entry["label"],
        }
    return None


def resolve_cli_actor() -> str:
    """Return a traceable actor identifier for local terminal invocations."""
    try:
        user = getpass.getuser() or "unknown"
    except Exception:
        user = "unknown"
    return f"CLI:{user}"


def verify_live_execution_auth(
    dry_run: bool,
    admin_token: str | None = None,
) -> tuple[bool, str]:
    """Verify authorization before executing non-dry-run (live Azure) operations.

    - ``dry_run=True`` is always permitted (safe simulation).
    - ``dry_run=False`` requires ``OPTICLOUD_ADMIN_TOKEN`` to be configured in the
      environment AND matched by *admin_token* via constant-time comparison.
    """
    if dry_run:
        return True, "Dry-run simulation permitted"

    expected = os.getenv("OPTICLOUD_ADMIN_TOKEN", "").strip()
    if not expected:
        return (
            False,
            "Live execution blocked: OPTICLOUD_ADMIN_TOKEN is not configured in environment.",
        )

    if not admin_token or not hmac.compare_digest(admin_token.strip(), expected):
        return (
            False,
            "Live execution denied: invalid or missing OPTICLOUD_ADMIN_TOKEN.",
        )

    return True, "Live execution authorized via OPTICLOUD_ADMIN_TOKEN"
