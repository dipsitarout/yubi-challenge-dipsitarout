# Reproducible runtime: base image pinned by multi-arch index digest (amd64 + arm64),
# every Python dependency pinned by version AND sha256 hash (pip --require-hashes).
FROM python:3.12.7-slim-bookworm@sha256:60d9996b6a8a3689d36db740b49f4327be3be09a21122bd02fb8895abb38b50d

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.lock .
RUN pip install --require-hashes --only-binary=:all: -r requirements.lock

COPY src ./src
COPY tests ./tests
COPY pyproject.toml README.md ./

RUN useradd --create-home --uid 1000 app && mkdir -p /app/out && chown -R app /app
USER app

# Default: generate sample data -> train -> calibrate -> stream test -> value universe -> report
ENTRYPOINT ["python", "-m", "illiquid_val"]
CMD ["run", "--out", "/app/out"]
