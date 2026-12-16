# Isolated Linux container for the System 1 Jev ADR Classifier (`adr-model`).
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/cache/huggingface \
    TOKENIZERS_PARALLELISM=false

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create an unprivileged runtime user and isolated cache/output directories.
RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /app /cache/huggingface /artifacts \
    && chown -R appuser:appgroup /app /cache /artifacts

WORKDIR /app

# Cache heavy third-party Python wheels before copying project source code.
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.5.0" \
    && pip install "transformers>=4.48.0" "safetensors>=0.4.5" "numpy>=1.26.0" "pytest>=8.0.0"

COPY pyproject.toml README.md /app/
COPY src /app/src
RUN pip install --no-deps . \
    && chown -R appuser:appgroup /app

# Copy read-only verified manifest, documentation, and verification tests.
COPY data /app/data
COPY docs /app/docs
COPY tests /app/tests

USER appuser:appgroup

ENTRYPOINT ["adr-model"]
CMD ["run-initial", "--repo-root", "/app", "--manifest", "/app/data/verified_adr_manifest.json", "--output-dir", "/artifacts/initial-run"]
