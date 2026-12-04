"""
OptiCloud.ai — Database Helpers

Read-only queries against the pipeline's SQLite database.
Every function handles missing-db / empty-table gracefully.
"""

import json
import os
import sqlite3
import sys
import pandas as pd

_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from Agents.state_machines import (
    DEPLOY_FAILURE_STATUSES,
    DEPLOY_SUCCESS_STATUSES,
    DeploymentStatus,
)

_DB = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'metrics.db'
)

_SUCCESS_VALUES = {s.value for s in DEPLOY_SUCCESS_STATUSES}
_FAILURE_VALUES = {s.value for s in DEPLOY_FAILURE_STATUSES}


def db_exists() -> bool:
    """Return True if the SQLite database file exists on disk."""
    return os.path.exists(_DB)


def _conn():
    """Return a connection, or None when the database file is absent."""
    return sqlite3.connect(_DB) if db_exists() else None


# ── Metrics ────────────────────────────────────────────────────────────────

def metrics(hours: int = 24) -> pd.DataFrame:
    """VM metrics for the last *hours* (pass 0 for everything)."""
    if not db_exists():
        return pd.DataFrame()
    try:
        base = ("SELECT timestamp, cpu_percent, available_memory, "
                "disk_read_ops, disk_write_ops, "
                "network_in_bytes, network_out_bytes FROM vm_metrics ")
        with sqlite3.connect(_DB) as conn:
            if hours:
                q = base + "ORDER BY timestamp DESC LIMIT ?"
                df = pd.read_sql_query(q, conn, params=(hours * 12,))
            else:
                df = pd.read_sql_query(base + "ORDER BY timestamp", conn)
        if not df.empty:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df.sort_values('timestamp', inplace=True)
        return df
    except Exception:
        return pd.DataFrame()


# ── Decisions ──────────────────────────────────────────────────────────────

def decisions(limit: int = 100) -> pd.DataFrame:
    """Recent optimisation decisions."""
    if not db_exists():
        return pd.DataFrame()
    try:
        with sqlite3.connect(_DB) as conn:
            df = pd.read_sql_query(
                "SELECT id, timestamp, action, current_size, recommended_size, "
                "reason, confidence, risk_level, estimated_monthly_savings, "
                "status, dry_run "
                "FROM optimization_decisions ORDER BY timestamp DESC LIMIT ?",
                conn, params=(limit,),
            )
        if not df.empty:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df
    except Exception:
        return pd.DataFrame()


# ── Explanation ────────────────────────────────────────────────────────────

def _classify_llm_mode(model: str | None, narrative: str | None) -> str:
    """Return canonical mode tag ('offline', 'error', or 'live') for an explanation row."""
    if (narrative or '').startswith('[LLM ERROR]'):
        return 'error'
    if not model or model == 'offline':
        return 'offline'
    return 'live'


def _parse_context(raw_ctx) -> dict:
    """Safely parse context_json into a dictionary."""
    if isinstance(raw_ctx, dict):
        return raw_ctx
    if isinstance(raw_ctx, str) and raw_ctx.strip():
        try:
            parsed = json.loads(raw_ctx)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def explanation(decision_id) -> dict | None:
    """Return explanation metadata & narrative for a decision, or None."""
    if not db_exists():
        return None
    try:
        with sqlite3.connect(_DB) as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT narrative, llm_model_used, summary_one_liner, llm_cost_usd, "
                "timestamp, prompt_tokens, completion_tokens, context_json "
                "FROM explanations WHERE decision_id = ? "
                "ORDER BY timestamp DESC, id DESC LIMIT 1",
                (int(decision_id),),
            )
            row = cur.fetchone()
        if not row:
            return None
        model = row[1] or 'offline'
        mode = _classify_llm_mode(model, row[0])
        return {
            'text': row[0],
            'model': model,
            'mode': mode,
            'summary': row[2],
            'cost_usd': row[3] or 0.0,
            'timestamp': row[4],
            'prompt_tokens': row[5] or 0,
            'completion_tokens': row[6] or 0,
            'context': _parse_context(row[7]),
        }
    except Exception:
        return None


def explanations(limit: int = 50) -> pd.DataFrame:
    """Recent AI explanations enriched with linked decision and deployment context."""
    if not db_exists():
        return pd.DataFrame()
    try:
        query = (
            "SELECT e.id, e.timestamp, e.decision_id, e.deployment_id, "
            "e.narrative, e.summary_one_liner, e.llm_model_used, "
            "e.prompt_tokens, e.completion_tokens, e.llm_cost_usd, e.context_json, "
            "d.action, d.current_size, d.recommended_size, d.reason, "
            "d.confidence, d.risk_level, d.estimated_monthly_savings, "
            "d.status AS decision_status, dep.status AS deploy_status "
            "FROM explanations e "
            "LEFT JOIN optimization_decisions d ON e.decision_id = d.id "
            "LEFT JOIN deployment_logs dep ON e.deployment_id = dep.id "
            "ORDER BY e.timestamp DESC, e.id DESC LIMIT ?"
        )
        with sqlite3.connect(_DB) as conn:
            df = pd.read_sql_query(query, conn, params=(int(limit),))
        if not df.empty:
            df['timestamp'] = pd.to_datetime(
                df['timestamp'], format='ISO8601', errors='coerce', utc=True
            )
            df['mode'] = [
                _classify_llm_mode(m, n)
                for m, n in zip(df['llm_model_used'], df['narrative'])
            ]
        return df
    except Exception:
        return pd.DataFrame()


def latest_explanation() -> dict | None:
    """Return the most recent explanation record as a dictionary, or None."""
    df = explanations(limit=1)
    if df.empty:
        return None
    row = df.iloc[0].to_dict()
    row['context'] = _parse_context(row.get('context_json'))
    return row


def explanation_stats() -> dict:
    """Aggregate LLM observability telemetry across all recorded explanations."""
    stats = {
        'total': 0,
        'live_count': 0,
        'offline_count': 0,
        'error_count': 0,
        'total_prompt_tokens': 0,
        'total_completion_tokens': 0,
        'total_cost_usd': 0.0,
        'latest_model': '—',
        'latest_mode': 'none',
    }
    if not db_exists():
        return stats
    try:
        with sqlite3.connect(_DB) as conn:
            rows = conn.execute(
                "SELECT llm_model_used, narrative, prompt_tokens, completion_tokens, llm_cost_usd "
                "FROM explanations ORDER BY timestamp DESC, id DESC"
            ).fetchall()
        if not rows:
            return stats
        stats['total'] = len(rows)
        stats['latest_model'] = rows[0][0] or 'offline'
        stats['latest_mode'] = _classify_llm_mode(rows[0][0], rows[0][1])
        for model, narrative, p_tok, c_tok, cost in rows:
            mode = _classify_llm_mode(model, narrative)
            if mode == 'live':
                stats['live_count'] += 1
            elif mode == 'error':
                stats['error_count'] += 1
            else:
                stats['offline_count'] += 1
            stats['total_prompt_tokens'] += int(p_tok or 0)
            stats['total_completion_tokens'] += int(c_tok or 0)
            stats['total_cost_usd'] += float(cost or 0.0)
        stats['total_cost_usd'] = round(stats['total_cost_usd'], 6)
        return stats
    except Exception:
        return stats


# ── Summary KPIs ───────────────────────────────────────────────────────────

def summary() -> dict:
    """Aggregate statistics for the overview page."""
    s = dict(
        metrics=0, decisions=0, deploys=0, savings=0.0,
        avg_cpu=0.0, down=0, up=0, hold=0, ok=0, fail=0, skipped=0,
        dry_run=True,
    )
    if not db_exists():
        return s

    with sqlite3.connect(_DB) as conn:
        c = conn.cursor()

        def q(sql, default=0):
            try:
                c.execute(sql)
                res = c.fetchone()
                return res[0] if res and res[0] is not None else default
            except Exception:
                return default

        s['metrics']   = q("SELECT COUNT(*) FROM vm_metrics")
        s['decisions'] = q("SELECT COUNT(*) FROM optimization_decisions")
        s['deploys']   = q("SELECT COUNT(*) FROM deployment_logs")
        s['savings']   = round(
            q("SELECT COALESCE(SUM(estimated_monthly_savings),0) "
              "FROM optimization_decisions WHERE action='downsize' AND status != 'rejected'", 0.0), 2
        )
        s['avg_cpu'] = round(
            q("SELECT COALESCE(AVG(cpu_percent),0) FROM "
              "(SELECT cpu_percent FROM vm_metrics "
              "ORDER BY timestamp DESC LIMIT 72)", 0.0), 1
        )

        latest_dry = q(
            "SELECT dry_run FROM deployment_logs ORDER BY id DESC LIMIT 1",
            None,
        )
        if latest_dry is None:
            latest_dry = q(
                "SELECT dry_run FROM optimization_decisions ORDER BY id DESC LIMIT 1",
                None,
            )
        if latest_dry is not None:
            s['dry_run'] = bool(latest_dry)

        try:
            for a, n in c.execute(
                "SELECT action, COUNT(*) FROM optimization_decisions GROUP BY action"
            ):
                if a == 'downsize':
                    s['down'] = n
                elif a == 'upsize':
                    s['up'] = n
                elif a == 'hold':
                    s['hold'] = n
        except Exception:
            pass

        try:
            for st, n in c.execute(
                "SELECT status, COUNT(*) FROM deployment_logs GROUP BY status"
            ):
                st_l = (st or '').lower()
                if st_l in _SUCCESS_VALUES:
                    s['ok'] += n
                elif st_l in _FAILURE_VALUES:
                    s['fail'] += n
                elif st_l == DeploymentStatus.SKIPPED.value:
                    s['skipped'] += n
        except Exception:
            pass

    return s
