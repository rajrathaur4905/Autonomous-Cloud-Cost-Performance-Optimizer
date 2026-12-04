FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install build tools needed by Prophet / CmdStan
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Create non-root runtime user
RUN groupadd --system appuser && useradd --system --gid appuser --create-home appuser

WORKDIR /app

# Install Python dependencies (including Gunicorn from requirements.txt)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source code (excludes .env, venv, and local data files via .dockerignore)
COPY . .

# Ensure data directory exists and is owned by the non-root user
RUN mkdir -p /app/data && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/')"

# Seed synthetic data if metrics.db doesn't exist, then start Dash via Gunicorn
CMD ["sh", "-c", "if [ ! -f /app/data/metrics.db ]; then python data/generate_synthetic_data.py --days 5; fi && exec gunicorn --chdir dashboard app:server --bind 0.0.0.0:${PORT:-8000} --workers 1 --threads 4 --timeout 120"]
