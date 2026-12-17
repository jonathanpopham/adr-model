# Stage 1: Compile std-only Rust `trailtracker` v0.1.1 at pinned SHA `07a63af4`.
FROM rust:slim-bookworm AS trailtracker-builder

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN git clone https://github.com/jonathanpopham/trailtracker.git /src/trailtracker \
    && cd /src/trailtracker \
    && git checkout 07a63af4565ee3be443cdfe6731852fa21c266e7 \
    && rm -f rust-toolchain.toml \
    && cargo build --release --locked

# Stage 2: Hardened isolated Linux container for `adr-model` + `trailtracker`.
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/cache/huggingface \
    HF_MODULES_CACHE=/cache/huggingface/modules \
    TRAILTRACKER_CACHE_DIR=/tmp/trailtracker-cache \
    TOKENIZERS_PARALLELISM=false

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=trailtracker-builder /src/trailtracker/target/release/trailtracker /usr/local/bin/trailtracker

# Create an unprivileged runtime user and isolated cache/output directories.
RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /app /cache/huggingface /artifacts \
    && chown -R appuser:appgroup /app /cache /artifacts

WORKDIR /app

# Cache heavy third-party Python wheels before copying project source code.
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.5.0" \
    && pip install "transformers>=4.48.0" "safetensors>=0.4.5" "numpy>=1.26.0" "einops>=0.8.0" "pytest>=8.0.0"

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
