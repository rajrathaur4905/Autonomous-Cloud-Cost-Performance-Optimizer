"""
Tests for all explicit state machines across OptiCloud.ai.
Run with:
    .\venv\Scripts\python.exe -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pandas as pd

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from Agents.state_machines import (
    AuthMode,
    ConfidenceLevel,
    CooldownState,
    DataSourceMode,
    DeploymentStateMachine,
    DeploymentStatus,
    ForecastChartMode,
    ForecastStatus,
    InvalidStateTransitionError,
    LLMTransportMode,
    PipelineStage,
    RiskLevel,
    ScalingAction,
    VMTierStateMachine,
    is_azure_configured,
    is_placeholder_value,
)
from Agents.agent_deploy import DeployAgent
from Agents.agent_explain import ExplainAgent
from Agents.agent_forecast import ForecastAgent
from Agents.agent_monitor import LocalMonitor, build_azure_credential
from Agents.agent_optimize import OptimizeAgent
from config.app import get_monitor, run_pipeline


class TestStateMachineCore(unittest.TestCase):
    def test_deployment_state_machine_valid_and_invalid_transitions(self):
        sm = DeploymentStateMachine()
        self.assertEqual(sm.state, DeploymentStatus.PENDING)
        sm.transition(DeploymentStatus.APPROVED, "ok")
        sm.transition(DeploymentStatus.EXECUTING, "run")
        sm.transition(DeploymentStatus.COMPLETED, "done")
        sm.transition(DeploymentStatus.ROLLED_BACK, "revert")
        self.assertEqual(len(sm.history), 4)

        with self.assertRaises(InvalidStateTransitionError):
            sm.transition(DeploymentStatus.COMPLETED, "cannot un-rollback")

        sm_hold = DeploymentStateMachine()
        sm_hold.transition(DeploymentStatus.SKIPPED, "hold")
        with self.assertRaises(InvalidStateTransitionError):
            sm_hold.transition(DeploymentStatus.EXECUTING)

    def test_vm_tier_state_machine_boundaries(self):
        vm = VMTierStateMachine("Standard_B1s")
        self.assertIsNone(vm.preview(ScalingAction.DOWNSIZE))
        self.assertFalse(vm.can_transition(ScalingAction.DOWNSIZE))
        with self.assertRaises(InvalidStateTransitionError):
            vm.step(ScalingAction.DOWNSIZE)

        self.assertEqual(vm.step(ScalingAction.UPSIZE), "Standard_B1ms")
        self.assertEqual(vm.step(ScalingAction.HOLD), "Standard_B1ms")

        vm_top = VMTierStateMachine("Standard_B4ms")
        self.assertIsNone(vm_top.preview(ScalingAction.UPSIZE))
        with self.assertRaises(InvalidStateTransitionError):
            vm_top.step(ScalingAction.UPSIZE)

    def test_placeholder_and_azure_config_guards(self):
        self.assertTrue(is_placeholder_value(None))
        self.assertTrue(is_placeholder_value("your-subscription-id-here"))
        self.assertTrue(is_placeholder_value("paste-your-key"))
        self.assertFalse(
            is_azure_configured(
                "your-subscription-id-here",
                "/subscriptions/1234/resourceGroups/dummy/providers/Microsoft.Compute/virtualMachines/dummy",
            )
        )
        self.assertTrue(
            is_azure_configured(
                "11111111-2222-3333-4444-555555555555",
                "/subscriptions/11111111/resourceGroups/prod-rg/providers/Microsoft.Compute/virtualMachines/app-vm",
            )
        )


class TestAgentStateMachines(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "test_metrics.db")

    def tearDown(self):
        # On Windows, SQLite WAL/journal files may still be held briefly;
        # swallow cleanup errors so the test suite stays green.
        try:
            self.tmp.cleanup()
        except (PermissionError, NotADirectoryError, OSError):
            pass

    def _seed_metrics(self, cpu_value: float = 10.0, points: int = 36):
        now = datetime.now(timezone.utc)
        rows = [
            (
                (now - timedelta(minutes=5 * (points - i))).isoformat(),
                cpu_value,
                800_000_000.0,
                10.0,
                5.0,
                1000.0,
                1000.0,
            )
            for i in range(points)
        ]
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vm_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    cpu_percent REAL,
                    available_memory REAL,
                    disk_read_ops REAL,
                    disk_write_ops REAL,
                    network_in_bytes REAL,
                    network_out_bytes REAL,
                    collected_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                """
            )
            conn.executemany(
                """
                INSERT INTO vm_metrics (
                    timestamp, cpu_percent, available_memory,
                    disk_read_ops, disk_write_ops,
                    network_in_bytes, network_out_bytes
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()

    def test_deploy_hold_transitions_to_skipped_and_syncs_decision(self):
        monitor = LocalMonitor(db_path=self.db_path)
        forecaster = MagicMock()
        forecaster.get_forecast.return_value = {
            "history": pd.DataFrame({"ds": [pd.Timestamp("2026-01-01 00:00:00")]}),
            "forecast": pd.DataFrame({
                "ds": [pd.Timestamp("2026-01-01 01:00:00")],
                "yhat": [45.0],
                "yhat_lower": [40.0],
                "yhat_upper": [50.0],
            }),
        }
        opt = OptimizeAgent(monitor, forecaster, current_vm_size="Standard_B2s", db_path=self.db_path, dry_run=True)
        decision = opt.evaluate()
        with sqlite3.connect(self.db_path) as conn:
            decision["id"] = conn.execute("SELECT id FROM optimization_decisions ORDER BY id DESC LIMIT 1").fetchone()[0]

        deployer = DeployAgent(current_vm_size="Standard_B2s", db_path=self.db_path, dry_run=True)
        dep = deployer.execute_decision(decision)

        self.assertEqual(dep["status"], DeploymentStatus.SKIPPED.value)
        with sqlite3.connect(self.db_path) as conn:
            opt_status = conn.execute(
                "SELECT status FROM optimization_decisions WHERE id = ?", (decision["id"],)
            ).fetchone()[0]
        self.assertEqual(opt_status, DeploymentStatus.SKIPPED.value)

    def test_cooldown_ignores_rejected_and_failed_decisions(self):
        monitor = LocalMonitor(db_path=self.db_path)
        forecaster = MagicMock()
        opt = OptimizeAgent(monitor, forecaster, current_vm_size="Standard_B2s", db_path=self.db_path, dry_run=True)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO optimization_decisions (
                    timestamp, resource_id, action, current_size, recommended_size,
                    reason, confidence, risk_level, estimated_monthly_savings,
                    forecast_summary, status, dry_run
                ) VALUES (?, ?, 'downsize', 'Standard_B2s', 'Standard_B1ms', 'test', 'high', 'HIGH', 864.0, '{}', 'rejected', 1)
                """,
                (datetime.now(timezone.utc).isoformat(), "vm-1"),
            )
            conn.commit()

        state, _ = opt.get_cooldown_state()
        self.assertEqual(state, CooldownState.READY)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO optimization_decisions (
                    timestamp, resource_id, action, current_size, recommended_size,
                    reason, confidence, risk_level, estimated_monthly_savings,
                    forecast_summary, status, dry_run
                ) VALUES (?, ?, 'downsize', 'Standard_B2s', 'Standard_B1ms', 'test', 'high', 'LOW', 864.0, '{}', 'dry_run', 1)
                """,
                (datetime.now(timezone.utc).isoformat(), "vm-1"),
            )
            conn.commit()

        state, _ = opt.get_cooldown_state()
        self.assertEqual(state, CooldownState.ACTIVE)

    def test_optimize_boundary_reason_text_and_rollback(self):
        monitor = LocalMonitor(db_path=self.db_path)
        forecaster = MagicMock()
        forecaster.get_forecast.return_value = {
            "history": pd.DataFrame({"ds": [pd.Timestamp("2026-01-01 00:00:00")]}),
            "forecast": pd.DataFrame({
                "ds": [pd.Timestamp("2026-01-01 01:00:00")],
                "yhat": [8.0],
                "yhat_lower": [5.0],
                "yhat_upper": [12.0],
            }),
        }
        opt_min = OptimizeAgent(monitor, forecaster, current_vm_size="Standard_B1s", db_path=self.db_path, dry_run=True)
        dec_min = opt_min.evaluate()
        self.assertEqual(dec_min["action"], ScalingAction.HOLD.value)
        self.assertIn("Required downsize", dec_min["reason"])

        opt = OptimizeAgent(monitor, forecaster, current_vm_size="Standard_B2s", db_path=self.db_path, dry_run=True)
        dec = opt.evaluate()
        with sqlite3.connect(self.db_path) as conn:
            dec["id"] = conn.execute("SELECT id FROM optimization_decisions ORDER BY id DESC LIMIT 1").fetchone()[0]

        deployer = DeployAgent(current_vm_size="Standard_B2s", db_path=self.db_path, dry_run=True)
        dep = deployer.execute_decision(dec)
        self.assertEqual(dep["status"], DeploymentStatus.DRY_RUN.value)
        self.assertEqual(deployer.current_vm_size, "Standard_B1ms")
        self.assertEqual(DeployAgent.get_effective_vm_size(self.db_path), "Standard_B1ms")

        rb = deployer.rollback_deployment(dep["id"])
        self.assertEqual(rb["status"], DeploymentStatus.ROLLED_BACK.value)
        self.assertEqual(deployer.current_vm_size, "Standard_B2s")
        self.assertEqual(DeployAgent.get_effective_vm_size(self.db_path), "Standard_B2s")

    def test_live_resize_retries_max_retries_on_transient_failure(self):
        with patch("Agents.agent_deploy.ComputeManagementClient") as mock_client_cls, \
             patch("Agents.agent_deploy.build_azure_credential", return_value=(MagicMock(), AuthMode.DEFAULT_CREDENTIAL)), \
             patch("Agents.agent_deploy.time.sleep"):
            mock_vm = MagicMock()
            mock_poller = MagicMock()
            mock_client = mock_client_cls.return_value

            # After resize, validation calls .get() with expand="instanceView".
            # Return a VM mock whose hardware_profile matches the target size.
            mock_vm_validated = MagicMock()
            mock_vm_validated.hardware_profile.vm_size = "Standard_B1ms"
            mock_vm_validated.provisioning_state = "Succeeded"
            mock_vm_validated.instance_view = None

            # .get() calls: 3 during retry resize + 1 for validation
            mock_client.virtual_machines.get.side_effect = [
                mock_vm, mock_vm, mock_vm,   # resize retries
                mock_vm_validated,            # post-change validation
            ]
            mock_client.virtual_machines.begin_create_or_update.side_effect = [
                RuntimeError("transient 1"),
                RuntimeError("transient 2"),
                mock_poller,
            ]

            deployer = DeployAgent(
                current_vm_size="Standard_B2s",
                db_path=self.db_path,
                dry_run=False,
                subscription_id="11111111-2222-3333-4444-555555555555",
            )
            res = deployer.execute_decision({
                "action": "downsize",
                "confidence": "high",
                "risk_level": "LOW",
                "recommended_size": "Standard_B1ms",
                "resource_id": "/subscriptions/1111/resourceGroups/rg/providers/Microsoft.Compute/virtualMachines/vm",
            })
            self.assertEqual(res["status"], DeploymentStatus.COMPLETED.value)
            self.assertEqual(mock_client.virtual_machines.begin_create_or_update.call_count, 3)

    def test_explain_transport_modes_and_model_fallback(self):
        exp_offline = ExplainAgent(db_path=self.db_path, api_key="paste-your-key")
        self.assertEqual(exp_offline.transport_mode, LLMTransportMode.OFFLINE)
        out = exp_offline.explain({"action": "hold", "current_size": "Standard_B2s"}, {})
        self.assertEqual(out["llm_status"], "offline")
        self.assertEqual(out["llm_model_used"], "offline")

        with patch("Agents.agent_explain.genai", None), \
             patch("Agents.agent_explain.requests.post") as mock_post:
            resp_404 = MagicMock(status_code=404, text="not found")
            resp_200 = MagicMock(status_code=200)
            resp_200.json.return_value = {
                "candidates": [{"content": {"parts": [{"text": "Mock explanation."}]}}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
            }
            mock_post.side_effect = [resp_404, resp_200]
            exp_rest = ExplainAgent(db_path=self.db_path, api_key="real-key-123", model="custom-model")
            self.assertEqual(exp_rest.transport_mode, LLMTransportMode.REST_API)
            res = exp_rest.explain({"action": "downsize", "current_size": "Standard_B2s", "recommended_size": "Standard_B1ms"}, {})
            self.assertEqual(res["llm_status"], "ok")
            self.assertEqual(res["llm_model_used"], "gemini-flash-lite-latest")
            self.assertEqual(exp_rest.model, "custom-model")

    def test_end_to_end_pipeline_and_effective_vm_size_persistence(self):
        self._seed_metrics(cpu_value=8.0, points=36)
        with patch("config.app.is_azure_configured", return_value=False):
            res1 = run_pipeline(dry_run=True, db_path=self.db_path)
        self.assertTrue(res1["ok"])
        self.assertEqual(res1["data_source_mode"], DataSourceMode.LOCAL_SQLITE.value)
        self.assertIn(res1["deployment"]["status"], {DeploymentStatus.DRY_RUN.value, DeploymentStatus.SKIPPED.value, DeploymentStatus.REJECTED.value})

        # Verify ForecastAgent status field on insufficient data
        empty_db = os.path.join(self.tmp.name, "empty.db")
        fc = ForecastAgent(LocalMonitor(db_path=empty_db))
        breach = fc.check_threshold_breach("cpu_percent")
        self.assertEqual(breach["status"], ForecastStatus.INSUFFICIENT_DATA.value)

    def test_auth_mode_selection(self):
        with patch.dict(
            os.environ,
            {"AZURE_TENANT_ID": "", "AZURE_CLIENT_ID": "", "AZURE_CLIENT_SECRET": ""},
            clear=False,
        ):
            _, mode = build_azure_credential()
            self.assertEqual(mode, AuthMode.DEFAULT_CREDENTIAL)
        with patch.dict(
            os.environ,
            {
                "AZURE_TENANT_ID": "11111111-2222-3333-4444-555555555555",
                "AZURE_CLIENT_ID": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
                "AZURE_CLIENT_SECRET": "secret-123",
            },
            clear=False,
        ):
            _, mode = build_azure_credential()
            self.assertEqual(mode, AuthMode.SERVICE_PRINCIPAL)

    def test_dashboard_db_summary_classification(self):
        import dashboard.db as dash_db

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("CREATE TABLE vm_metrics (id INTEGER PRIMARY KEY, timestamp TEXT, cpu_percent REAL)")
            conn.execute("INSERT INTO vm_metrics (timestamp, cpu_percent) VALUES ('2026-11-26T00:00:00+00:00', 22.0)")
            conn.execute(
                "CREATE TABLE optimization_decisions (id INTEGER PRIMARY KEY, timestamp TEXT, action TEXT, estimated_monthly_savings REAL, status TEXT, dry_run BOOLEAN)"
            )
            conn.execute("INSERT INTO optimization_decisions VALUES (1, '2026-11-26T00:00:00+00:00', 'hold', 0, 'skipped', 1)")
            conn.execute("INSERT INTO optimization_decisions VALUES (2, '2026-11-26T00:05:00+00:00', 'downsize', 864, 'dry_run', 1)")
            conn.execute("CREATE TABLE deployment_logs (id INTEGER PRIMARY KEY, status TEXT, dry_run BOOLEAN)")
            conn.execute("INSERT INTO deployment_logs VALUES (1, 'skipped', 1)")
            conn.execute("INSERT INTO deployment_logs VALUES (2, 'dry_run', 1)")
            conn.execute("INSERT INTO deployment_logs VALUES (3, 'failed', 1)")
            conn.commit()

        orig_db = dash_db._DB
        try:
            dash_db._DB = self.db_path
            s = dash_db.summary()
            self.assertEqual(s["ok"], 1)
            self.assertEqual(s["fail"], 1)
            self.assertEqual(s["skipped"], 1)
        finally:
            dash_db._DB = orig_db

    # ------------------------------------------------------------------
    #  Memory Safety Guard Tests
    # ------------------------------------------------------------------
    def _seed_metrics_with_memory(
        self, cpu_value: float, available_memory: float, points: int = 36
    ):
        """Seed vm_metrics with given CPU and available_memory values."""
        now = datetime.now(timezone.utc)
        rows = [
            (
                (now - timedelta(minutes=5 * (points - i))).isoformat(),
                cpu_value,
                available_memory,
                10.0,
                5.0,
                1000.0,
                1000.0,
            )
            for i in range(points)
        ]
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vm_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    cpu_percent REAL,
                    available_memory REAL,
                    disk_read_ops REAL,
                    disk_write_ops REAL,
                    network_in_bytes REAL,
                    network_out_bytes REAL,
                    collected_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                """
            )
            conn.executemany(
                """
                INSERT INTO vm_metrics (
                    timestamp, cpu_percent, available_memory,
                    disk_read_ops, disk_write_ops,
                    network_in_bytes, network_out_bytes
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()

    def test_memory_guard_blocks_downsize_when_memory_tight(self):
        """Downsize should be blocked when used memory > 80% of target RAM."""
        # Current VM: Standard_B2s (4 GB RAM).  Target downsize → Standard_B1ms (2 GB).
        # Set available_memory = 0.5 GB → used = 3.5 GB.
        # 3.5 GB > 80% of 2 GB (1.6 GB) → block.
        self._seed_metrics_with_memory(
            cpu_value=5.0,  # low CPU triggers downsize
            available_memory=0.5 * 1_073_741_824,  # 0.5 GB in bytes
        )

        monitor = LocalMonitor(db_path=self.db_path)
        forecaster = MagicMock()
        forecaster.get_forecast.return_value = {
            "history": pd.DataFrame({"ds": [pd.Timestamp("2026-01-01 00:00:00")]}),
            "forecast": pd.DataFrame({
                "ds": [pd.Timestamp("2026-01-01 01:00:00")],
                "yhat": [8.0],
                "yhat_lower": [5.0],
                "yhat_upper": [12.0],  # max_upper < 20 → CPU says downsize
            }),
        }

        opt = OptimizeAgent(
            monitor, forecaster,
            current_vm_size="Standard_B2s",
            db_path=self.db_path,
            dry_run=True,
        )
        decision = opt.evaluate()

        self.assertEqual(decision["action"], ScalingAction.HOLD.value)
        self.assertIn("Memory safety block", decision["reason"])

    def test_memory_guard_allows_downsize_when_memory_free(self):
        """Downsize should proceed when used memory is well within target RAM."""
        # Current VM: Standard_B2s (4 GB RAM).  Target downsize → Standard_B1ms (2 GB).
        # Set available_memory = 3.5 GB → used = 0.5 GB.
        # 0.5 GB < 80% of 2 GB (1.6 GB) → allow.
        self._seed_metrics_with_memory(
            cpu_value=5.0,
            available_memory=3.5 * 1_073_741_824,  # 3.5 GB in bytes
        )

        monitor = LocalMonitor(db_path=self.db_path)
        forecaster = MagicMock()
        forecaster.get_forecast.return_value = {
            "history": pd.DataFrame({"ds": [pd.Timestamp("2026-01-01 00:00:00")]}),
            "forecast": pd.DataFrame({
                "ds": [pd.Timestamp("2026-01-01 01:00:00")],
                "yhat": [8.0],
                "yhat_lower": [5.0],
                "yhat_upper": [12.0],
            }),
        }

        opt = OptimizeAgent(
            monitor, forecaster,
            current_vm_size="Standard_B2s",
            db_path=self.db_path,
            dry_run=True,
        )
        decision = opt.evaluate()

        self.assertEqual(decision["action"], ScalingAction.DOWNSIZE.value)
        self.assertEqual(decision["recommended_size"], "Standard_B1ms")

    # ------------------------------------------------------------------
    #  Post-Change Health Validation & Auto-Rollback Tests
    # ------------------------------------------------------------------
    def test_dry_run_post_change_validation_always_passes(self):
        """In dry-run mode, post-change validation should pass automatically."""
        monitor = LocalMonitor(db_path=self.db_path)
        forecaster = MagicMock()
        forecaster.get_forecast.return_value = {
            "history": pd.DataFrame({"ds": [pd.Timestamp("2026-01-01 00:00:00")]}),
            "forecast": pd.DataFrame({
                "ds": [pd.Timestamp("2026-01-01 01:00:00")],
                "yhat": [8.0], "yhat_lower": [5.0], "yhat_upper": [12.0],
            }),
        }
        # Need vm_metrics table for memory guard to not block
        self._seed_metrics_with_memory(cpu_value=5.0, available_memory=3.5 * 1_073_741_824)

        opt = OptimizeAgent(monitor, forecaster, current_vm_size="Standard_B2s", db_path=self.db_path, dry_run=True)
        dec = opt.evaluate()
        with sqlite3.connect(self.db_path) as conn:
            dec["id"] = conn.execute("SELECT id FROM optimization_decisions ORDER BY id DESC LIMIT 1").fetchone()[0]

        deployer = DeployAgent(current_vm_size="Standard_B2s", db_path=self.db_path, dry_run=True)
        dep = deployer.execute_decision(dec)

        self.assertEqual(dep["status"], DeploymentStatus.DRY_RUN.value)
        self.assertEqual(deployer.current_vm_size, "Standard_B1ms")

    def test_live_validation_failure_triggers_auto_rollback(self):
        """When post-change validation fails in live mode, auto-rollback should fire."""
        with patch("Agents.agent_deploy.ComputeManagementClient") as mock_client_cls, \
             patch("Agents.agent_deploy.build_azure_credential", return_value=(MagicMock(), AuthMode.DEFAULT_CREDENTIAL)), \
             patch("Agents.agent_deploy.time.sleep"):

            mock_vm = MagicMock()
            mock_poller = MagicMock()
            mock_client = mock_client_cls.return_value
            mock_client.virtual_machines.get.return_value = mock_vm
            mock_client.virtual_machines.begin_create_or_update.return_value = mock_poller

            # First .get() during resize succeeds; second .get() for validation
            # returns wrong VM size to simulate validation failure
            mock_vm_after = MagicMock()
            mock_vm_after.hardware_profile.vm_size = "Standard_B2s"  # WRONG — should be B1ms
            mock_vm_after.provisioning_state = "Succeeded"
            mock_vm_after.instance_view = None

            mock_client.virtual_machines.get.side_effect = [
                mock_vm,        # for resize .get()
                mock_vm_after,  # for validation .get() — returns wrong size
                mock_vm,        # for rollback resize .get()
            ]
            # begin_create_or_update: first for resize, second for rollback
            mock_client.virtual_machines.begin_create_or_update.side_effect = [
                mock_poller,  # resize succeeds
                mock_poller,  # rollback succeeds
            ]

            deployer = DeployAgent(
                current_vm_size="Standard_B2s",
                db_path=self.db_path,
                dry_run=False,
                subscription_id="11111111-2222-3333-4444-555555555555",
            )
            res = deployer.execute_decision({
                "action": "downsize",
                "confidence": "high",
                "risk_level": "LOW",
                "recommended_size": "Standard_B1ms",
                "resource_id": "/subscriptions/1111/resourceGroups/rg/providers/Microsoft.Compute/virtualMachines/vm",
            })

            self.assertEqual(res["status"], DeploymentStatus.ROLLED_BACK.value)
            self.assertIn("Auto-rollback", res["execution_details"])
            # VM size should revert to original
            self.assertEqual(deployer.current_vm_size, "Standard_B2s")

    def test_validating_state_in_deployment_state_machine(self):
        """VALIDATING state should transition correctly in the state machine."""
        sm = DeploymentStateMachine()
        sm.transition(DeploymentStatus.APPROVED, "ok")
        sm.transition(DeploymentStatus.EXECUTING, "run")
        sm.transition(DeploymentStatus.VALIDATING, "checking health")
        self.assertEqual(sm.state, DeploymentStatus.VALIDATING)

        # Can go to COMPLETED
        self.assertTrue(sm.can_transition(DeploymentStatus.COMPLETED))
        # Can go to ROLLED_BACK
        self.assertTrue(sm.can_transition(DeploymentStatus.ROLLED_BACK))

        sm.transition(DeploymentStatus.COMPLETED, "all good")
        self.assertEqual(sm.state, DeploymentStatus.COMPLETED)

    # ------------------------------------------------------------------
    #  Structured Audit Log, Approval Routing & Expiration Tests
    # ------------------------------------------------------------------
    def test_audit_logger_append_only_jsonl(self):
        """AuditLogger writes append-only JSONL records with full provenance."""
        from Agents.audit_logger import AuditLogger, RULE_VERSION

        audit_path = os.path.join(self.tmp.name, "audit.jsonl")
        audit = AuditLogger(path=audit_path)

        rec1 = audit.log_event(
            event_type="decision",
            actor="OptimizeAgent",
            action="downsize",
            risk_level="LOW",
            approval_status="pending",
            before_state="Standard_B2s",
            after_state="Standard_B1ms",
            metric_inputs={"avg_predicted": 10.0},
            thresholds={"downsize_upper": 20.0},
            dry_run=True,
            details="Low CPU",
        )
        rec2 = audit.log_event(
            event_type="deployment",
            actor="DeployAgent",
            action="downsize",
            risk_level="LOW",
            approval_status="auto_approved",
            before_state="Standard_B2s",
            after_state="Standard_B1ms",
            validation_result="pass",
            dry_run=True,
            details="Dry run OK",
        )

        records = audit.read_log(last_n=10)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["event_id"], rec1["event_id"])
        self.assertEqual(records[0]["rule_version"], RULE_VERSION)
        self.assertEqual(records[1]["event_id"], rec2["event_id"])
        self.assertEqual(records[1]["validation_result"], "pass")

    def test_high_risk_approval_routing_dry_run_vs_live(self):
        """HIGH-risk decisions route through AWAITING_APPROVAL: auto-approved in dry_run, rejected in live."""
        audit_path = os.path.join(self.tmp.name, "audit.jsonl")

        # Dry-run: HIGH risk should route through AWAITING_APPROVAL, log approval event, and auto-approve
        deployer_dry = DeployAgent(
            current_vm_size="Standard_B2s",
            db_path=self.db_path,
            dry_run=True,
            audit_path=audit_path,
        )
        with patch("Agents.agent_deploy.BLACKOUT_WINDOW_UTC", None):
            res_dry = deployer_dry.execute_decision({
                "action": "downsize",
                "confidence": "high",
                "risk_level": "HIGH",
                "recommended_size": "Standard_B1ms",
                "resource_id": "vm-1",
            })
        self.assertEqual(res_dry["status"], DeploymentStatus.DRY_RUN.value)

        from Agents.audit_logger import AuditLogger
        events = AuditLogger(path=audit_path).read_log()
        event_types = [e["event_type"] for e in events]
        self.assertIn("approval", event_types)
        self.assertIn("deployment", event_types)

        # Live mode: HIGH risk should route to AWAITING_APPROVAL then REJECTED (awaiting human approval)
        with patch("Agents.agent_deploy.ComputeManagementClient"), \
             patch("Agents.agent_deploy.build_azure_credential", return_value=(MagicMock(), AuthMode.DEFAULT_CREDENTIAL)), \
             patch("Agents.agent_deploy.BLACKOUT_WINDOW_UTC", None):
            deployer_live = DeployAgent(
                current_vm_size="Standard_B2s",
                db_path=self.db_path,
                dry_run=False,
                subscription_id="11111111-2222-3333-4444-555555555555",
                audit_path=audit_path,
            )
            res_live = deployer_live.execute_decision({
                "action": "downsize",
                "confidence": "high",
                "risk_level": "HIGH",
                "recommended_size": "Standard_B1ms",
                "resource_id": "/subscriptions/1111/resourceGroups/rg/providers/Microsoft.Compute/virtualMachines/vm",
            })
        self.assertEqual(res_live["status"], DeploymentStatus.REJECTED.value)
        self.assertIn("awaiting_approval", res_live["execution_details"])

    def test_decision_expiration_and_blackout_window(self):
        """Expired decisions and decisions during blackout window should be rejected."""
        audit_path = os.path.join(self.tmp.name, "audit.jsonl")
        deployer = DeployAgent(
            current_vm_size="Standard_B2s",
            db_path=self.db_path,
            dry_run=True,
            audit_path=audit_path,
        )

        # 1. Expired decision (60 minutes old > 30 min max)
        stale_ts = (datetime.now(timezone.utc) - timedelta(minutes=60)).isoformat()
        with patch("Agents.agent_deploy.BLACKOUT_WINDOW_UTC", None):
            res_expired = deployer.execute_decision({
                "timestamp": stale_ts,
                "action": "downsize",
                "confidence": "high",
                "risk_level": "LOW",
                "recommended_size": "Standard_B1ms",
                "resource_id": "vm-1",
            })
        self.assertEqual(res_expired["status"], DeploymentStatus.REJECTED.value)
        self.assertIn("expired", res_expired["error_message"].lower())

        # 2. Blackout window active (simulate current UTC hour inside blackout)
        current_utc_hour = datetime.now(timezone.utc).hour
        blackout = (current_utc_hour, (current_utc_hour + 1) % 24)
        with patch("Agents.agent_deploy.BLACKOUT_WINDOW_UTC", blackout):
            res_blackout = deployer.execute_decision({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "action": "downsize",
                "confidence": "high",
                "risk_level": "LOW",
                "recommended_size": "Standard_B1ms",
                "resource_id": "vm-1",
            })
        self.assertEqual(res_blackout["status"], DeploymentStatus.REJECTED.value)
        self.assertIn("Blackout window active", res_blackout["error_message"])

    def test_awaiting_approval_state_machine_transitions(self):
        """AWAITING_APPROVAL transitions to APPROVED or REJECTED cleanly."""
        sm = DeploymentStateMachine()
        sm.transition(DeploymentStatus.AWAITING_APPROVAL, "HIGH risk")
        self.assertEqual(sm.state, DeploymentStatus.AWAITING_APPROVAL)
        self.assertTrue(sm.can_transition(DeploymentStatus.APPROVED))
        self.assertTrue(sm.can_transition(DeploymentStatus.REJECTED))
        self.assertFalse(sm.can_transition(DeploymentStatus.EXECUTING))
        sm.transition(DeploymentStatus.APPROVED, "Human approved")
        self.assertEqual(sm.state, DeploymentStatus.APPROVED)

    # ------------------------------------------------------------------
    #  RBAC Auth & CLI Execution Guard Tests
    # ------------------------------------------------------------------
    def test_auth_guard_rbac_and_live_token(self):
        """authenticate_user validates roles and verify_live_execution_auth gates live runs."""
        from Agents.auth_guard import (
            UserRole,
            authenticate_user,
            resolve_cli_actor,
            verify_live_execution_auth,
        )

        admin = authenticate_user("sre-admin", "opticloud-sre-2026")
        self.assertIsNotNone(admin)
        self.assertEqual(admin["role"], UserRole.ADMIN.value)

        viewer = authenticate_user("finops-viewer", "viewer-2026")
        self.assertIsNotNone(viewer)
        self.assertEqual(viewer["role"], UserRole.VIEWER.value)

        self.assertIsNone(authenticate_user("sre-admin", "wrong-pass"))
        self.assertIsNone(authenticate_user("unknown", "opticloud-sre-2026"))

        self.assertTrue(resolve_cli_actor().startswith("CLI:"))

        # Dry-run always allowed
        ok_dry, _ = verify_live_execution_auth(dry_run=True)
        self.assertTrue(ok_dry)

        # Live blocked when OPTICLOUD_ADMIN_TOKEN unset
        with patch.dict(os.environ, {"OPTICLOUD_ADMIN_TOKEN": ""}, clear=False):
            ok_no_cfg, msg = verify_live_execution_auth(dry_run=False, admin_token="any")
            self.assertFalse(ok_no_cfg)
            self.assertIn("not configured", msg)

        # Live gated by token match
        with patch.dict(os.environ, {"OPTICLOUD_ADMIN_TOKEN": "secret-tok-99"}, clear=False):
            ok_bad, _ = verify_live_execution_auth(dry_run=False, admin_token="wrong")
            self.assertFalse(ok_bad)
            ok_good, _ = verify_live_execution_auth(dry_run=False, admin_token="secret-tok-99")
            self.assertTrue(ok_good)

    def test_pipeline_blocks_unauthorized_live_run(self):
        """run_pipeline(dry_run=False) fails fast without a valid OPTICLOUD_ADMIN_TOKEN."""
        with patch.dict(os.environ, {"OPTICLOUD_ADMIN_TOKEN": "tok-123"}, clear=False):
            res = run_pipeline(dry_run=False, db_path=self.db_path, admin_token="bad-tok")
        self.assertFalse(res["ok"])
        self.assertEqual(res["mode"], "unauthorized")

    def test_dashboard_rbac_blocks_viewer_pipeline_trigger(self):
        """Dashboard trigger_pipeline must reject viewer role server-side."""
        import dashboard.app as dash_app

        pill, trig, stage = dash_app.trigger_pipeline(
            1, 0, {"username": "finops-viewer", "role": "viewer"}
        )
        self.assertEqual(stage, PipelineStage.ERROR.value)
        self.assertEqual(trig, 0)
        self.assertIn("Access Denied", str(pill.children))

    def test_dashboard_flask_session_blocks_forged_client_store_and_hides_demo_creds(self):
        """HTTP requests must trust signed Flask session over client Store and hide demo creds by default."""
        import dashboard.app as dash_app

        # 1. Forged client Store payload cannot bypass server-side Flask session
        with dash_app.server.test_request_context("/"):
            pill, trig, stage = dash_app.trigger_pipeline(
                1, 0, {"username": "forged", "role": "admin"}
            )
            self.assertEqual(stage, PipelineStage.ERROR.value)
            self.assertEqual(trig, 0)
            self.assertIn("Access Denied", str(pill.children))

            page_el, _, _ = dash_app.route(
                "/overview", {"username": "forged", "role": "admin"}
            )
            self.assertIn("Admin Only (Read-Only)", str(page_el))

        # 2. Demo credentials strip is hidden unless OPTICLOUD_SHOW_DEMO_CREDS=true
        with patch.dict(os.environ, {"OPTICLOUD_SHOW_DEMO_CREDS": "false"}, clear=False):
            self.assertNotIn("opticloud-sre-2026", str(dash_app._login_view()))
        with patch.dict(os.environ, {"OPTICLOUD_SHOW_DEMO_CREDS": "true"}, clear=False):
            self.assertIn("opticloud-sre-2026", str(dash_app._login_view()))

    def test_azure_monitor_timespan_uses_utc_zulu_format(self):
        """_fetch_metric must format timespan with 'Z' (no '+00:00') for Azure REST query safety."""
        from Agents.agent_monitor import MonitorAgent

        with patch("Agents.agent_monitor.MonitorManagementClient") as mock_client_cls, \
             patch("Agents.agent_monitor.build_azure_credential", return_value=(MagicMock(), AuthMode.SERVICE_PRINCIPAL)):
            mock_resp = MagicMock()
            mock_resp.value = []
            mock_client = mock_client_cls.return_value
            mock_client.metrics.list.return_value = mock_resp

            agent = MonitorAgent(
                subscription_id="11111111-2222-3333-4444-555555555555",
                resource_id="/subscriptions/1111/resourceGroups/rg/providers/Microsoft.Compute/virtualMachines/vm",
                db_path=self.db_path,
            )
            start = datetime(2026, 12, 4, 8, 44, 24, 865333, tzinfo=timezone.utc)
            end = datetime(2026, 12, 4, 9, 44, 24, 865333, tzinfo=timezone.utc)
            agent._fetch_metric("Percentage CPU", start, end)

            kwargs = mock_client.metrics.list.call_args.kwargs
            self.assertEqual(
                kwargs["timespan"],
                "2026-12-04T08:44:24Z/2026-12-04T09:44:24Z",
            )
            self.assertNotIn("+", kwargs["timespan"])
            self.assertNotIn(" ", kwargs["timespan"])

    def test_dashboard_explanations_db_and_callbacks(self):
        """Dashboard db helpers, Overview card, Decisions drawer, and /explanations route render explanations."""
        import json
        import dashboard.db as dash_db
        import dashboard.app as dash_app

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "CREATE TABLE vm_metrics (id INTEGER PRIMARY KEY, timestamp TEXT, cpu_percent REAL, "
                "available_memory REAL, disk_read_ops REAL, disk_write_ops REAL, network_in_bytes REAL, network_out_bytes REAL)"
            )
            conn.execute(
                "INSERT INTO vm_metrics (timestamp, cpu_percent, available_memory, disk_read_ops, disk_write_ops, network_in_bytes, network_out_bytes) "
                "VALUES ('2026-12-04T10:00:00+00:00', 14.0, 2000000000, 10, 5, 1000, 1000)"
            )
            conn.execute(
                "CREATE TABLE optimization_decisions (id INTEGER PRIMARY KEY, timestamp TEXT, action TEXT, "
                "current_size TEXT, recommended_size TEXT, reason TEXT, confidence TEXT, risk_level TEXT, "
                "estimated_monthly_savings REAL, status TEXT, dry_run BOOLEAN)"
            )
            conn.execute(
                "INSERT INTO optimization_decisions VALUES (1, '2026-12-04T10:05:00+00:00', 'downsize', "
                "'Standard_B2s', 'Standard_B1ms', 'Low predicted CPU', 'high', 'LOW', 864.0, 'dry_run', 1)"
            )
            conn.execute(
                "INSERT INTO optimization_decisions VALUES (2, '2026-12-04T10:15:00+00:00', 'hold', "
                "'Standard_B1ms', NULL, 'Cooldown active', 'high', 'LOW', 0.0, 'skipped', 1)"
            )
            conn.execute("CREATE TABLE deployment_logs (id INTEGER PRIMARY KEY, status TEXT, dry_run BOOLEAN)")
            conn.execute("INSERT INTO deployment_logs VALUES (1, 'dry_run', 1)")
            conn.execute("INSERT INTO deployment_logs VALUES (2, 'skipped', 1)")
            conn.execute(
                "CREATE TABLE explanations (id INTEGER PRIMARY KEY, timestamp TEXT, decision_id INTEGER, "
                "deployment_id INTEGER, narrative TEXT, summary_one_liner TEXT, llm_model_used TEXT, "
                "prompt_tokens INTEGER, completion_tokens INTEGER, llm_cost_usd REAL, context_json TEXT)"
            )
            ctx1 = json.dumps({"forecast_avg_predicted": 12.5, "forecast_max_upper": 18.0})
            ctx2 = json.dumps({"forecast_avg_predicted": 14.0, "forecast_max_upper": 19.2})
            conn.execute(
                "INSERT INTO explanations VALUES (1, '2026-12-04T10:05:05+00:00', 1, 1, "
                "'Downsized VM to save ₹864/mo.', 'DOWNSIZE: Standard_B2s → Standard_B1ms | Savings: ₹864/mo', "
                "'gemini-flash-lite-latest', 300, 150, 0.000068, ?)",
                (ctx1,),
            )
            conn.execute(
                "INSERT INTO explanations VALUES (2, '2026-12-04T10:15:05+00:00', 2, 2, "
                "'Held VM due to cooldown.', 'HOLD: Standard_B1ms → None | Savings: ₹0/mo', "
                "'offline', 0, 0, 0.0, ?)",
                (ctx2,),
            )
            conn.commit()

        orig_db = dash_db._DB
        orig_app_db = dash_app.db._DB
        try:
            dash_db._DB = self.db_path
            dash_app.db._DB = self.db_path

            # DB helpers
            all_exp = dash_db.explanations()
            self.assertEqual(len(all_exp), 2)
            latest = dash_db.latest_explanation()
            self.assertIsNotNone(latest)
            self.assertEqual(latest["decision_id"], 2)
            self.assertEqual(latest["mode"], "offline")

            stats = dash_db.explanation_stats()
            self.assertEqual(stats["total"], 2)
            self.assertEqual(stats["live_count"], 1)
            self.assertEqual(stats["offline_count"], 1)
            self.assertEqual(stats["total_prompt_tokens"], 300)
            self.assertEqual(stats["total_completion_tokens"], 150)

            # Route /explanations
            page_el, title, crumb = dash_app.route("/explanations", {"username": "sre-admin", "role": "admin"})
            self.assertEqual(title, "Explanations")
            self.assertEqual(crumb, "Explanations")
            self.assertIn("ex-feed", str(page_el))

            # Overview includes Latest AI Explanation card
            ov_res = dash_app.update_overview(0, 0)
            ov_explain = ov_res[14]
            self.assertIn("Held VM due to cooldown.", str(ov_explain))

            # Decisions auto-selects row 0 and shows explanation
            rows, selected = dash_app.update_decisions("all", 0)
            self.assertEqual(len(rows), 2)
            self.assertEqual(selected, [0])
            style, summary, reason, text, _meta = dash_app.show_explanation(selected, rows)
            self.assertEqual(style["display"], "block")
            self.assertIn("HOLD: Standard_B1ms", str(summary))
            self.assertEqual(reason, "Cooldown active")
            self.assertEqual(text, "Held VM due to cooldown.")

            # Explanations page callback + filters
            k_tot, _, k_mod, _, k_tok, _, k_cost, _, feed = dash_app.update_explanations("downsize", "live", 0, 0)
            self.assertEqual(k_tot, "2")
            self.assertEqual(k_mod, "offline")
            self.assertEqual(k_tok, "450")
            self.assertIn("0.00007", k_cost)
            self.assertIn("Downsized VM to save", str(feed))
            self.assertNotIn("Held VM due to cooldown.", str(feed))
        finally:
            dash_db._DB = orig_db
            dash_app.db._DB = orig_app_db


if __name__ == "__main__":
    unittest.main()
