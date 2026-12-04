FROM python:3.10-slim

# Install build tools needed by Prophet / CmdStan
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies + Gunicorn production WSGI server
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn

# Copy project source code (excludes .env and venv via .dockerignore)
COPY . .

# Ensure data directory exists and is writable
RUN mkdir -p /app/data && chmod -R 777 /app/data

EXPOSE 8000

# Seed synthetic data if metrics.db doesn't exist, then start Dash via Gunicorn
CMD ["sh", "-c", "if [ ! -f /app/data/metrics.db ]; then python data/generate_synthetic_data.py --days 5; fi && gunicorn --chdir dashboard app:server --bind 0.0.0.0:${PORT:-8000} --workers 1 --threads 4 --timeout 120"]