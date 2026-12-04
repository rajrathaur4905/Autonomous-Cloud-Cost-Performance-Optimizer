# ☁️ Autonomous Cloud Cost & Performance Optimizer (`OptiCloud.ai`)

> A multi-agent AI system that **monitors**, **forecasts**, **optimizes**, **deploys**, and **explains** cloud resource decisions — autonomously — on Microsoft Azure, with full offline synthetic-data simulation and an interactive Dash dashboard.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Azure](https://img.shields.io/badge/Azure-Cloud-0078D4?logo=microsoftazure&logoColor=white)](https://azure.microsoft.com/)
[![Prophet](https://img.shields.io/badge/Prophet-Time--Series-1877F2?logo=meta&logoColor=white)](https://facebook.github.io/prophet/)
[![Gemini](https://img.shields.io/badge/Google%20Gemini-Explainability-4285F4?logo=googlegemini&logoColor=white)](https://ai.google.dev/)
[![Dash](https://img.shields.io/badge/Plotly%20Dash-Dashboard-008DE4?logo=plotly&logoColor=white)](https://dash.plotly.com/)
[![Docker](https://img.shields.io/badge/Docker-Gunicorn-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#license)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Agent Pipeline & State Machines](#agent-pipeline--state-machines)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Dashboard](#dashboard)
- [Synthetic Data Generator](#synthetic-data-generator)
- [Testing](#testing)
- [Tech Stack](#tech-stack)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

Cloud cost optimization remains one of the most challenging problems in modern infrastructure management. Resources are often over-provisioned "just in case", leading to significant waste, or under-provisioned, leading to performance degradation and SLA breaches.

**Autonomous Cloud Cost & Performance Optimizer (`OptiCloud.ai`)** solves this with a closed-loop pipeline of five specialized agents coordinated by `config/app.py` and backed by explicit state machines in `Agents/state_machines.py`:

1. **Monitor** VM-level metrics from Azure Monitor (or fall back to local SQLite via `LocalMonitor`)
2. **Forecast** future resource utilization and threshold breaches using Facebook Prophet
3. **Optimize** VM sizing via rule-based heuristics, risk scoring, tier bounds, and a cooldown state machine
4. **Deploy** (or dry-run simulate) VM resizes via Azure Compute SDK with validated lifecycle transitions, retries, and rollback support
5. **Explain** every decision in plain English using Google Gemini (with automatic REST/SDK fallback and offline mode)

---

## Key Features

| Feature                        | Description                                                                                                       |
| ------------------------------ | ----------------------------------------------------------------------------------------------------------------- |
| 🔍 **Hybrid Monitoring**       | Collects CPU, memory, disk I/O, and network metrics from Azure Monitor (`Z` UTC timespan) or reads local `metrics.db` offline |
| 📈 **Time-Series Forecasting** | Uses Facebook Prophet to predict metric trends, detect anomalies, and flag predicted threshold breaches           |
| ⚙️ **Rule-Based Optimization** | Evaluates `upsize` / `downsize` / `hold` decisions across Azure B-series tiers with cooldowns, memory headroom guard, risk scoring, and INR cost savings |
| 🔄 **Explicit State Machines** | Centralizes validated transitions (`DeploymentStateMachine`, `VMTierStateMachine`, `CooldownState`, `VALIDATING`) |
| 🚀 **Safe Deployment & Rollback** | Executes VM resizing via Azure Compute SDK with pre-flight guards (30m expiration, UTC blackout window, `HIGH`-risk approval routing), retries, post-change validation, dry-run mode, and auto-rollback |
| 🔐 **RBAC & Audit Trail**      | Enforces role-based login (`SRE Admin` / `FinOps Viewer`) with signed Flask sessions, CLI live token guard (`OPTICLOUD_ADMIN_TOKEN`), and append-only `data/audit.jsonl` provenance |
| 💬 **Gemini Explanations**     | Generates FinOps audit narratives via Google Gemini (SDK or REST API with model fallback) or offline templates    |
| 📊 **Plotly Dash Dashboard**   | Multi-page warm editorial web UI (`/overview`, `/metrics`, `/forecasts`, `/decisions`, `/explanations`) with 3D flip login portal and live pipeline run |
| 🐳 **Container Ready**         | Hardened non-root `Dockerfile` (`appuser`, Gunicorn WSGI, `HEALTHCHECK`, auto-seeding) and `.dockerignore`        |
| 🧪 **Synthetic Data Generator**| Produces realistic VM metric data with daily cycles, weekend patterns, and random spikes for offline testing      |

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Azure Cloud Platform                         │
│  ┌─────────────┐    ┌──────────────┐    ┌──────────────────────┐   │
│  │  Azure VM    │    │ Azure Monitor │    │ Compute Mgmt Client  │   │
│  │  (Target)    │───▶│    (Metrics)  │    │   (Resize Actions)   │   │
│  └─────────────┘    └──────┬───────┘    └──────────▲───────────┘   │
└──────────────────────────────┼──────────────────────┼───────────────┘
                               │ (or LocalMonitor offline fallback)
                   ┌───────────▼───────────┐          │
                   │  Agent 1: MONITOR     │          │
                   │  (Collect & Store)    │          │
                   └───────────┬───────────┘          │
                               │                      │
                   ┌───────────▼───────────┐          │
                   │  Agent 2: FORECAST    │          │
                   │  (Prophet ML Model)   │          │
                   └───────────┬───────────┘          │
                               │                      │
                   ┌───────────▼───────────┐          │
                   │  Agent 3: OPTIMIZE    │          │
                   │  (Decision Engine)    │          │
                   └───────────┬───────────┘          │
                               │                      │
                   ┌───────────▼───────────┐          │
                   │  Agent 4: DEPLOY      │──────────┘
                   │  (Execute/Dry-Run/RB) │
                   └───────────┬───────────┘
                               │
                   ┌───────────▼───────────┐
                   │  Agent 5: EXPLAIN     │
                   │  (Gemini Narratives)  │
                   └───────────┬───────────┘
                               │
             ┌─────────────────▼─────────────────┐
             │  SQLite Database (data/metrics.db) │
             │  vm_metrics · optimization_decisions│
             │  deployment_logs · explanations    │
             └─────────────────┬─────────────────┘
                               │
                   ┌───────────▼───────────┐
                   │  Plotly Dash UI       │
                   │  (http://localhost:8050)│
                   └───────────────────────┘
```

---

## Agent Pipeline & State Machines

All agent, orchestrator, and UI states are defined in [`Agents/state_machines.py`](Agents/state_machines.py):

### Agent 1 — Monitor Agent (`Agents/agent_monitor.py`)

Collects real-time performance metrics from **Azure Monitor** into `vm_metrics`, or switches to `LocalMonitor` (`DataSourceMode.LOCAL_SQLITE`) when Azure credentials are absent or contain template placeholders. Shares `build_azure_credential()` (`AuthMode.SERVICE_PRINCIPAL` vs `AuthMode.DEFAULT_CREDENTIAL`).

**Metrics collected:**
| Metric                   | Azure Name                  |
| ------------------------ | --------------------------- |
| CPU Utilisation (%)      | `Percentage CPU`            |
| Available Memory (bytes) | `Available Memory Bytes`    |
| Disk Read Ops/sec        | `Disk Read Operations/Sec`  |
| Disk Write Ops/sec       | `Disk Write Operations/Sec` |
| Network In (bytes)       | `Network In Total`          |
| Network Out (bytes)      | `Network Out Total`         |

### Agent 2 — Forecast Agent (`Agents/agent_forecast.py`)

Uses **Facebook Prophet** to forecast metric curves, detect anomalies outside the 95% uncertainty interval, and check threshold breaches (`ForecastStatus`: `ok`, `insufficient_data`, `no_future_points`, `breach_predicted`, `error`).

### Agent 3 — Optimize Agent (`Agents/agent_optimize.py`)

Evaluates scaling actions (`ScalingAction`: `upsize`, `downsize`, `hold`) over `VMTierStateMachine` (`Standard_B1s` → `Standard_B1ms` → `Standard_B2s` → `Standard_B2ms` → `Standard_B4ms`):
- **Cooldown guard (`CooldownState`):** 60-minute latch ignoring `rejected`, `failed`, and `skipped` entries and scoped per `dry_run` mode
- **Multi-metric memory safety guard (`_check_memory_safety`):** Blocks CPU-driven downsizes if recent used RAM exceeds `80%` (`MEMORY_HEADROOM_RATIO`) of the target SKU's memory
- **Risk assessment (`RiskLevel`):** `LOW`, `MEDIUM`, or `HIGH` based on forecast uncertainty band width
- **Savings estimator:** Monthly INR (₹) cost delta from `VM_SIZE_CATALOG`
- **Structured auditing:** Emits decision provenance records to `data/audit.jsonl` via `AuditLogger`

### Agent 4 — Deploy Agent (`Agents/agent_deploy.py`)

Executes or dry-runs decisions using `DeploymentStateMachine` and synchronizes `optimization_decisions.status` in SQLite:
- `hold` actions transition `pending -> skipped` (recorded neutrally, not as failures)
- Pre-flight validation guards reject stale decisions (`> 30 min`), enforce the UTC maintenance blackout window (`02:00–05:00 UTC`), route `HIGH`-risk actions through `awaiting_approval` (auto-approved only in dry-run), and log `rejected`/`expired` outcomes
- Valid resizes transition `pending -> approved -> executing -> validating -> dry_run | completed | failed | rolled_back` (with `MAX_RETRIES = 3` retry backoff for live Azure Compute SDK calls)
- **Post-change health validation & auto-rollback:** Verifies target VM size, `provisioning_state == "Succeeded"`, and `PowerState/running` after resize, automatically reverting to `previous_size` on failure
- `rollback_deployment(deployment_id)` transitions `completed | dry_run | failed -> rolled_back` using `previous_size`
- `DeployAgent.get_effective_vm_size()` recovers the active VM tier across pipeline runs

### Security, RBAC & Audit Layer (`Agents/auth_guard.py`, `Agents/audit_logger.py`)

- **Dashboard RBAC (`UserRole`):** `admin` (`SRE Admin`, full access) and `viewer` (`FinOps Viewer`, read-only) verified via constant-time `hmac.compare_digest()` and backed by signed server-side Flask sessions
- **CLI / Live Execution Guard (`verify_live_execution_auth`):** Blocks `dry_run=False` / `--no-dry-run` unless `OPTICLOUD_ADMIN_TOKEN` is configured and matched
- **Append-Only Audit Trail (`AuditLogger`):** Writes UUID-tagged UTC JSONL records (`security`, `decision`, `approval`, `deployment`) with actor identity (`Dashboard:<user>` or `CLI:<os_user>`) to `data/audit.jsonl`

### Agent 5 — Explain Agent (`Agents/agent_explain.py`)

Assembles decision, forecast, and deployment context and selects `LLMTransportMode`:
- `offline`: Generates structured fallback output when `GEMINI_API_KEY` is missing or a placeholder
- `genai_sdk` / `rest_api`: Calls **Google Gemini** (`LLM_MODEL`, falling back across `gemini-flash-lite-latest` and `gemini-3-flash-preview`) and logs token usage and USD cost to `explanations`

---

## Project Structure

```
Autonomous-Cloud-Cost-Performance-Optimizer/
│
├── Agents/                         # Core agents, security & state machines
│   ├── __init__.py
│   ├── state_machines.py           # Centralized enums & validated state machines
│   ├── auth_guard.py               # RBAC credentials, live token guard & actor resolver
│   ├── audit_logger.py             # Append-only JSONL audit trail (data/audit.jsonl)
│   ├── agent_monitor.py            # Agent 1 — Azure Monitor & LocalMonitor
│   ├── agent_forecast.py           # Agent 2 — Prophet forecasting & anomaly detection
│   ├── agent_optimize.py           # Agent 3 — Optimization engine, cooldown & memory guard
│   ├── agent_deploy.py             # Agent 4 — Execution, validation, dry-run & auto-rollback
│   └── agent_explain.py            # Agent 5 — Google Gemini audit explanations
│
├── config/
│   ├── settings.py                 # Central configuration (.env loader)
│   └── app.py                      # 5-agent pipeline orchestrator (run_pipeline)
│
├── dashboard/                      # Plotly Dash web application
│   ├── app.py                      # Dash/Flask server, signed sessions, routing & callbacks
│   ├── pages.py                    # Overview, Metrics, Forecasts, Decisions & Explanations layouts
│   ├── db.py                       # Read-only SQLite query & KPI aggregation helpers
│   ├── assets/                     # Warm editorial glassmorphism CSS & SVG logo
│   └── README.md                   # Dashboard documentation
│
├── data/
│   ├── generate_synthetic_data.py  # Synthetic metric generator (tracked in Git)
│   ├── metrics.db                  # SQLite database (auto-generated, gitignored)
│   ├── audit.jsonl                 # Append-only audit log (auto-generated, gitignored)
│   └── forecast_*.png              # Saved forecast plots (gitignored)
│
├── tests/
│   └── test_state_machines.py      # 26 unit & integration tests (RBAC, safety, state machines)
│
├── app.py                          # CLI end-to-end pipeline walkthrough
├── demo_presentation.py            # Presentation demo script
├── Dockerfile                      # Non-root production container (Gunicorn + healthcheck)
├── .dockerignore
├── .env                            # Environment variables (not committed)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Prerequisites

- **Python** 3.10 or higher
- **Azure Subscription** with a target VM *(optional — runs locally with synthetic data)*
- **Azure Service Principal** with `Monitoring Reader` + `Virtual Machine Contributor` roles *(optional)*
- **Google Gemini API Key** *(optional — Agent 5 runs in offline fallback mode without it)*

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/Autonomous-Cloud-Cost-Performance-Optimizer.git
cd Autonomous-Cloud-Cost-Performance-Optimizer
```

### 2. Create and activate a virtual environment

```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Configuration

Create a `.env` file in `Autonomous-Cloud-Cost-Performance-Optimizer/`:

```env
# Azure Credentials (leave as placeholders or omit for local offline mode)
AZURE_SUBSCRIPTION_ID=your-subscription-id-here
AZURE_TENANT_ID=your-tenant-id-here
AZURE_CLIENT_ID=your-client-id-here
AZURE_CLIENT_SECRET=your-client-secret-here

# Azure VM Resource ID
AZURE_VM_RESOURCE_ID=/subscriptions/<sub-id>/resourceGroups/<rg>/providers/Microsoft.Compute/virtualMachines/<vm-name>

# Google Gemini API Key (optional — Agent 5 falls back to offline mode if unset)
GEMINI_API_KEY=your-gemini-api-key-here

# Gemini Model (default: gemini-flash-lite-latest)
LLM_MODEL=gemini-flash-lite-latest

# Live Execution Guard & Dashboard RBAC (optional — defaults provided for local dev)
OPTICLOUD_ADMIN_TOKEN=your-live-execution-token
OPTICLOUD_ADMIN_USER=sre-admin
OPTICLOUD_ADMIN_PASS=your-strong-admin-password
OPTICLOUD_VIEWER_USER=finops-viewer
OPTICLOUD_VIEWER_PASS=your-strong-viewer-password
FLASK_SECRET_KEY=your-random-secret-key
# OPTICLOUD_SHOW_DEMO_CREDS=false
# OPTICLOUD_SECURE_COOKIES=false
# DASH_DEBUG=false
```

> ⚠️ **Important**: `.env` is ignored by `.gitignore` and must never be committed with real credentials.

---

## Usage

### 1. Populate VM Metrics (`data/metrics.db`)

Choose **one** of the two paths below depending on whether you are running offline or against a live Azure VM (avoid running both on the same `data/metrics.db` if you want pure real Azure telemetry without synthetic rows):

#### Option A — Synthetic Data (Offline Quick Start)

```bash
python data/generate_synthetic_data.py --days 5 --replace --summary
```

#### Option B — Live Azure Telemetry (When Azure `.env` Is Configured)

Test Azure Monitor connectivity and pull the last 60 minutes (`PT5M` buckets):

```bash
python Agents/agent_monitor.py --lookback 60 --interval PT5M --summary
```

Or backfill multi-day Azure history so Prophet has enough data for daily/weekly seasonality (e.g. `1440` min = 24 hours, `7200` min = 5 days):

```bash
python Agents/agent_monitor.py --lookback 7200 --interval PT5M --summary
```

> 💡 **Note:** `python config/app.py` automatically calls `MonitorAgent.collect_metrics()` for the last **60 minutes** when Azure is configured, whereas `app.py` and `dashboard/app.py` read existing rows from `data/metrics.db`. Running `Agents/agent_monitor.py` first ensures sufficient real Azure history for `ForecastAgent` and the dashboard.

### 2. Run the Full 5-Agent Pipeline

Run the orchestrator (returns structured JSON, automatically choosing Azure Live or `LocalMonitor` and persisting VM tier state):

```bash
python config/app.py
```

Or run the formatted CLI walkthrough:

```bash
python app.py
```

### 3. Programmatic Usage

```python
from config.app import run_pipeline

result = run_pipeline(
    metric="cpu_percent",
    horizon_hours=4,
    lookback_hours=24,
    dry_run=True,
)
print(result["decision"]["action"], result["deployment"]["status"])
```

---

## Dashboard

Launch the interactive **Plotly Dash** web UI:

```bash
python dashboard/app.py
```

Then open **http://localhost:8050** in your browser. See [`dashboard/README.md`](dashboard/README.md) for full details on RBAC login, pages, callbacks, and UI state indicators.

### 4. Run with Docker (Production WSGI Container)

```bash
docker build -t opticloud-ai .
docker run --rm -p 8000:8000 \
  -e OPTICLOUD_ADMIN_PASS=your-strong-admin-password \
  -e OPTICLOUD_VIEWER_PASS=your-strong-viewer-password \
  -e FLASK_SECRET_KEY=your-random-secret-key \
  opticloud-ai
```

Then open **http://localhost:8000** (the container runs as non-root `appuser`, auto-seeds `data/metrics.db` on startup if missing, and serves `dashboard/app.py:server` via Gunicorn).

---

## Synthetic Data Generator

| Pattern      | Description                                                                                                     |
| ------------ | --------------------------------------------------------------------------------------------------------------- |
| **CPU**      | Daily sine-wave cycle peaking at 10 AM & 3 PM IST. Weekdays are ~30% busier. Random spikes simulate batch jobs. |
| **Memory**   | Inversely correlated with CPU — high load consumes more RAM. Base: 1 GB (B1s instance).                         |
| **Disk I/O** | Bursty read/write operations loosely following CPU patterns with added noise.                                   |
| **Network**  | Correlated with CPU; weekday mornings (6–8 AM IST) see upload spikes simulating backup jobs.                    |

```bash
python data/generate_synthetic_data.py                          # 5 days, 5-min intervals
python data/generate_synthetic_data.py --days 7 --interval 1 --replace
python data/generate_synthetic_data.py --summary-only
```

---

## Testing

Run the state-machine and pipeline test suite:

```bash
python -m unittest discover -s tests -v
```

---

## Tech Stack

| Layer                | Technology                                                     |
| -------------------- | -------------------------------------------------------------- |
| **Language**         | Python 3.10+                                                   |
| **Cloud Provider**   | Microsoft Azure (`azure-mgmt-monitor`, `azure-mgmt-compute`, `azure-identity`) |
| **ML / Forecasting** | Facebook Prophet (`prophet`), `pandas`, `numpy`, `matplotlib`  |
| **LLM**              | Google Gemini (`gemini-flash-lite-latest` via REST / `google-genai`) |
| **Database**         | SQLite (`data/metrics.db`)                                     |
| **Dashboard**        | Plotly Dash (`dash`, `plotly`, `Flask`, `gunicorn`)            |
| **Container**        | Docker (`python:3.10-slim`, non-root `appuser`, `HEALTHCHECK`) |
| **Config**           | `python-dotenv`                                                |

---

## Contributing

1. **Fork** the repository
2. **Create** a feature branch (`git checkout -b feature/your-feature`)
3. **Commit** your changes (`git commit -m "Add your feature"`)
4. **Push** to the branch (`git push origin feature/your-feature`)
5. **Open** a Pull Request

---

## License

This project is licensed under the **MIT License**.
