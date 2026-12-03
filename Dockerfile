FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install Arabic TrueType fonts for ReportLab RTL PDF invoices and curl for healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    fonts-hosny-amiri \
    fonts-dejavu-core \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY contracts ./contracts
COPY src ./src
COPY data ./data
COPY samples ./samples
COPY scripts ./scripts
COPY evals ./evals

RUN pip install --upgrade pip && pip install .

RUN mkdir -p /app/data/runtime/invoices

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
