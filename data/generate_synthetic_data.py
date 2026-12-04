"""
Synthetic Data Generator — Azure VM Metrics
=============================================
Populates `data/metrics.db` with realistic fake VM metric data so that
all 5 agents can be tested end-to-end without a live Azure subscription.

Generated patterns
------------------
- **CPU**: Daily sine-wave cycle (peaks at 10 AM & 3 PM IST, dips at 3 AM).
           Weekdays are ~30% busier than weekends.  Random spikes simulate
           batch jobs.
- **Available Memory**: Inversely correlated with CPU — high load eats RAM.
           Base: 1 GB on a B1s (1,073,741,824 bytes).
- **Disk Read/Write Ops**: Bursty; loosely follows CPU with extra noise.
- **Network In/Out**: Correlated with CPU; weekday mornings see upload spikes
           (backup jobs).

Usage
-----
    # Generate 5 days of data at 5-minute intervals (default)
    python data/generate_synthetic_data.py

    # Custom: 7 days at 1-minute intervals, replacing existing data
    python data/generate_synthetic_data.py --days 7 --interval 1 --replace

    # Quick check: 1 day, then print summary
    python data/generate_synthetic_data.py --days 1 --summary
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sqlite3
import sys
from datetime import datetime, timedelta, timezone

# ---------------------------------------------------------------------------
# Make sure config.settings is importable
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config.settings import DB_PATH


# ═══════════════════════════════════════════════════════════════════════════
#  Constants
# ═══════════════════════════════════════════════════════════════════════════

# B1s VM baseline specs
TOTAL_MEMORY_BYTES = 1_073_741_824  # 1 GB RAM

# Timezone offset for IST (UTC+5:30) — used to align "business hours" peaks
IST_OFFSET_HOURS = 5.5


# ═══════════════════════════════════════════════════════════════════════════
#  Signal generators
# ═══════════════════════════════════════════════════════════════════════════

def _hour_of_day_ist(dt_utc: datetime) -> float:
    """Return the fractional hour-of-day in IST for a UTC datetime."""
    ist_hour = (dt_utc.hour + dt_utc.minute / 60.0) + IST_OFFSET_HOURS
    return ist_hour % 24.0


def _daily_cycle(hour: float) -> float:
    """Return a 0–1 value representing the daily business activity level.

    Shape: two peaks (≈10 AM and ≈3 PM IST) with a small lunch dip,
    and a deep trough from midnight to 6 AM.
    """
    # Primary cycle: peaks around 1 PM IST (hour 13)
    primary = 0.5 * (1 + math.sin(2 * math.pi * (hour - 7) / 24))

    # Secondary bump for afternoon activity (peaks ≈ 3 PM)
    secondary = 0.2 * max(0, math.sin(2 * math.pi * (hour - 9) / 12))

    # Combine
    return min(1.0, primary + secondary)


def _is_weekend(dt_utc: datetime) -> bool:
    """Check if the datetime falls on Saturday or Sunday (IST)."""
    ist_dt = dt_utc + timedelta(hours=IST_OFFSET_HOURS)
    return ist_dt.weekday() >= 5  # 5=Saturday, 6=Sunday


def _random_spike(probability: float = 0.02, magnitude: float = 25.0) -> float:
    """Return a random spike value with the given probability."""
    if random.random() < probability:
        return random.uniform(magnitude * 0.5, magnitude)
    return 0.0


def _clamp(value: float, lo: float, hi: float) -> float:
    """Clamp a value to [lo, hi]."""
    return max(lo, min(hi, value))


# ═══════════════════════════════════════════════════════════════════════════
#  Metric generators (one row at a time)
# ═══════════════════════════════════════════════════════════════════════════

def generate_cpu(dt_utc: datetime, prev_cpu: float | None = None) -> float:
    """Generate a realistic CPU percentage for the given timestamp.

    The value combines:
      - daily cycle (business hours peak)
      - weekday/weekend factor
      - random noise (Gaussian)
      - occasional spikes (simulating batch jobs / deployments)
      - momentum from previous value (autocorrelation)
    """
    hour = _hour_of_day_ist(dt_utc)
    cycle = _daily_cycle(hour)

    # Base CPU from daily cycle: 5–65% on weekdays, 3–35% on weekends
    if _is_weekend(dt_utc):
        base = 3 + cycle * 32
    else:
        base = 5 + cycle * 60

    # Gaussian noise (±8%)
    noise = random.gauss(0, 4)

    # Spikes: 3% chance of a +15–30% burst
    spike = _random_spike(probability=0.03, magnitude=30)

    # Autocorrelation: blend 60% new signal + 40% previous value
    raw = base + noise + spike
    if prev_cpu is not None:
        raw = 0.6 * raw + 0.4 * prev_cpu

    return round(_clamp(raw, 0.5, 99.5), 2)


def generate_memory(cpu: float) -> float:
    """Generate available memory (bytes), inversely correlated with CPU.

    Higher CPU → more memory consumed → less available.
    """
    # CPU 0% → ~95% memory free;  CPU 100% → ~20% memory free
    free_fraction = 0.95 - (cpu / 100.0) * 0.75
    noise = random.gauss(0, 0.03)
    free_fraction = _clamp(free_fraction + noise, 0.10, 0.98)

    return round(TOTAL_MEMORY_BYTES * free_fraction, 0)


def generate_disk_read(cpu: float) -> float:
    """Disk read ops/sec — loosely follows CPU with bursty noise."""
    base = (cpu / 100.0) * 120  # 0–120 ops/sec scaled by load
    noise = random.gauss(0, 15)
    burst = _random_spike(probability=0.05, magnitude=200)  # occasional big reads
    return round(_clamp(base + noise + burst, 0, 800), 2)


def generate_disk_write(cpu: float) -> float:
    """Disk write ops/sec — similar to reads but typically lower."""
    base = (cpu / 100.0) * 80
    noise = random.gauss(0, 10)
    burst = _random_spike(probability=0.04, magnitude=150)
    return round(_clamp(base + noise + burst, 0, 600), 2)


def generate_network_in(cpu: float, dt_utc: datetime) -> float:
    """Network inbound bytes — correlates with activity, morning upload spikes."""
    hour = _hour_of_day_ist(dt_utc)
    base = (cpu / 100.0) * 5_000_000  # 0–5 MB scaled by load

    # Morning backup window (6–8 AM IST): heavy inbound
    if 6 <= hour <= 8 and not _is_weekend(dt_utc):
        base += random.uniform(10_000_000, 30_000_000)

    noise = random.gauss(0, 500_000)
    return round(_clamp(base + noise, 0, 100_000_000), 0)


def generate_network_out(cpu: float, dt_utc: datetime) -> float:
    """Network outbound bytes — generally lower than inbound."""
    base = (cpu / 100.0) * 3_000_000
    noise = random.gauss(0, 400_000)
    spike = _random_spike(probability=0.02, magnitude=8_000_000)
    return round(_clamp(base + noise + spike, 0, 80_000_000), 0)


# ═══════════════════════════════════════════════════════════════════════════
#  Full dataset generator
# ═══════════════════════════════════════════════════════════════════════════

def generate_dataset(
    days: int = 5,
    interval_minutes: int = 5,
    seed: int | None = 42,
) -> list[tuple]:
    """Generate a full dataset of synthetic VM metrics.

    Parameters
    ----------
    days : int
        Number of days of data to generate (counting backwards from now).
    interval_minutes : int
        Time between data points in minutes.
    seed : int | None
        Random seed for reproducibility. Pass None for truly random data.

    Returns
    -------
    list[tuple]
        Each tuple: (timestamp, cpu, memory, disk_r, disk_w, net_in, net_out)
    """
    if seed is not None:
        random.seed(seed)

    end_time = datetime.now(timezone.utc)
    start_time = end_time - timedelta(days=days)
    delta = timedelta(minutes=interval_minutes)

    rows: list[tuple] = []
    current = start_time
    prev_cpu: float | None = None

    while current <= end_time:
        cpu = generate_cpu(current, prev_cpu)
        memory = generate_memory(cpu)
        disk_r = generate_disk_read(cpu)
        disk_w = generate_disk_write(cpu)
        net_in = generate_network_in(cpu, current)
        net_out = generate_network_out(cpu, current)

        rows.append((
            current.isoformat(),
            cpu,
            memory,
            disk_r,
            disk_w,
            net_in,
            net_out,
        ))

        prev_cpu = cpu
        current += delta

    return rows


# ═══════════════════════════════════════════════════════════════════════════
#  Database writer
# ═══════════════════════════════════════════════════════════════════════════

def write_to_db(
    rows: list[tuple],
    db_path: str = DB_PATH,
    replace: bool = False,
) -> int:
    """Write generated rows into the vm_metrics SQLite table.

    Parameters
    ----------
    rows : list[tuple]
        Output from ``generate_dataset()``.
    db_path : str
        Path to the SQLite database file.
    replace : bool
        If True, drop all existing rows before inserting.

    Returns
    -------
    int
        Number of rows inserted.
    """
    os.makedirs(os.path.dirname(db_path), exist_ok=True)

    with sqlite3.connect(db_path) as conn:
        # Create table if it doesn't exist (mirrors agent_monitor.py schema)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS vm_metrics (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp        TEXT    NOT NULL,
                cpu_percent      REAL,
                available_memory REAL,
                disk_read_ops    REAL,
                disk_write_ops   REAL,
                network_in_bytes REAL,
                network_out_bytes REAL,
                collected_at     TEXT    NOT NULL DEFAULT (datetime('now'))
            );
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_vm_metrics_timestamp
            ON vm_metrics (timestamp);
        """)

        if replace:
            conn.execute("DELETE FROM vm_metrics")
            print("  🗑  Cleared existing data.")

        conn.executemany(
            """
            INSERT OR IGNORE INTO vm_metrics
                (timestamp, cpu_percent, available_memory,
                 disk_read_ops, disk_write_ops,
                 network_in_bytes, network_out_bytes)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()

        # Count total rows
        cursor = conn.execute("SELECT COUNT(*) FROM vm_metrics")
        total = cursor.fetchone()[0]

    return total


# ═══════════════════════════════════════════════════════════════════════════
#  Summary printer
# ═══════════════════════════════════════════════════════════════════════════

def print_summary(db_path: str = DB_PATH) -> None:
    """Print a quick summary of what's in the database."""
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute("SELECT COUNT(*) FROM vm_metrics")
        total = cur.fetchone()[0]

        cur = conn.execute("SELECT MIN(timestamp), MAX(timestamp) FROM vm_metrics")
        earliest, latest = cur.fetchone()

        metrics = {
            "cpu_percent": "%",
            "available_memory": " bytes",
            "disk_read_ops": " ops/s",
            "disk_write_ops": " ops/s",
            "network_in_bytes": " bytes",
            "network_out_bytes": " bytes",
        }

        print("\n" + "═" * 60)
        print("  📊  Database Summary")
        print("═" * 60)
        print(f"  Database    : {db_path}")
        print(f"  Total rows  : {total:,}")
        print(f"  Time range  : {earliest}")
        print(f"              → {latest}")
        print("─" * 60)

        for col, unit in metrics.items():
            cur = conn.execute(f"""
                SELECT ROUND(AVG({col}), 2),
                       ROUND(MIN({col}), 2),
                       ROUND(MAX({col}), 2)
                FROM vm_metrics
                WHERE {col} IS NOT NULL
            """)
            avg, mn, mx = cur.fetchone()
            if avg is not None:
                if "memory" in col or "network" in col:
                    # Show in MB for readability
                    print(f"  {col:22s}  avg={avg/1e6:>10,.1f} MB   "
                          f"min={mn/1e6:>10,.1f} MB   max={mx/1e6:>10,.1f} MB")
                else:
                    print(f"  {col:22s}  avg={avg:>10,.2f}{unit}  "
                          f"min={mn:>10,.2f}{unit}  max={mx:>10,.2f}{unit}")

        print("═" * 60)


# ═══════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic Azure VM metrics for testing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python data/generate_synthetic_data.py                    # 5 days, 5-min intervals
  python data/generate_synthetic_data.py --days 7           # 7 days
  python data/generate_synthetic_data.py --days 3 --replace # replace existing data
  python data/generate_synthetic_data.py --summary          # just print DB summary
        """,
    )
    parser.add_argument(
        "--days", type=int, default=5,
        help="Number of days of data to generate (default: 5)",
    )
    parser.add_argument(
        "--interval", type=int, default=5,
        help="Minutes between data points (default: 5)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42, use -1 for random)",
    )
    parser.add_argument(
        "--replace", action="store_true",
        help="Clear existing data before inserting",
    )
    parser.add_argument(
        "--summary", action="store_true",
        help="Print database summary after generation",
    )
    parser.add_argument(
        "--summary-only", action="store_true",
        help="Only print summary (skip generation)",
    )
    args = parser.parse_args()

    if args.summary_only:
        print_summary()
        return

    seed = args.seed if args.seed >= 0 else None

    print(f"\n🔧 Generating {args.days} days of synthetic VM metrics "
          f"at {args.interval}-minute intervals …")

    rows = generate_dataset(
        days=args.days,
        interval_minutes=args.interval,
        seed=seed,
    )
    print(f"  ✓ Generated {len(rows):,} data points.")

    total = write_to_db(rows, replace=args.replace)
    print(f"  ✓ Database now has {total:,} total rows.")
    print(f"  ✓ Saved to: {DB_PATH}")

    if args.summary:
        print_summary()

    print("\n✅ Done! You can now test the agents:")
    print("     python -m Agents.agent_forecast --metric cpu_percent --plot")
    print("     python -m Agents.agent_optimize")
    print()


if __name__ == "__main__":
    main()
