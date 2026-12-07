# ABCFold container image: one image per backend, plus a "core" image.
#
#   docker build -f containers/Dockerfile --build-arg BACKEND=boltz -t abcfold-boltz .
#   docker build -f containers/Dockerfile --build-arg BASE_IMAGE=ubuntu:22.04 -t abcfold-core .
#   (core: BACKEND empty, no CUDA needed)
#
# Run from the repository root (the build context must contain the abcfold
# source). The backend micromamba env is made by ABCFold itself
# (python -m abcfold.dry_run --env_only --<backend>), so the image has exactly
# the environment that `abcfold` would make. Model weights are NOT in the
# image: mount a weights folder and point HOME at it (the Nextflow pipeline
# does this with params.weights_dir).
#
# Keep in step with containers/abcfold.def (Apptainer build without Docker).

ARG BASE_IMAGE=nvidia/cuda:12.6.3-cudnn-devel-ubuntu22.04
FROM ${BASE_IMAGE}

ARG BACKEND=""
ARG MICROMAMBA_VERSION=2.3.3

ENV DEBIAN_FRONTEND=noninteractive \
    MAMBA_ROOT_PREFIX=/opt/micromamba \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    ABCFOLD_RUNTIME=micromamba \
    ABCFOLD_IN_IMAGE=1 \
    LAYERNORM_TYPE=torch \
    PATH=/opt/abcfold/bin:/usr/local/bin:${PATH}

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bzip2 ca-certificates curl git build-essential procps \
        libxrender1 libxext6 libsm6 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# micro.mamba.pm sometimes returns 500: retry, then use the GitHub release
RUN if ! curl -fsSL --retry 5 --retry-all-errors \
            "https://micro.mamba.pm/api/micromamba/linux-64/${MICROMAMBA_VERSION}" \
            -o /tmp/micromamba.tar.bz2 \
        || ! tar -xjf /tmp/micromamba.tar.bz2 -C /usr/local bin/micromamba; then \
        curl -fsSL --retry 5 --retry-all-errors -o /usr/local/bin/micromamba \
            "https://github.com/mamba-org/micromamba-releases/releases/download/${MICROMAMBA_VERSION}-0/micromamba-linux-64" \
        && chmod +x /usr/local/bin/micromamba ; \
    fi \
    && rm -f /tmp/micromamba.tar.bz2 \
    && micromamba --version

COPY . /opt/abcfold-src

# ABCFold itself, in its own env (same as a normal install)
RUN micromamba create -y -p /opt/abcfold -c conda-forge python=3.11 \
    && /opt/abcfold/bin/pip install /opt/abcfold-src \
    && rm -rf /opt/abcfold-src

# The backend env, made by ABCFold (no weights)
RUN if [ -n "${BACKEND}" ]; then \
        mkdir -p /tmp/build-home \
        && HOME=/tmp/build-home python -m abcfold.dry_run --env_only "--${BACKEND}" \
        && rm -rf /tmp/build-home ; \
    fi \
    && micromamba clean -afy \
    && rm -rf /root/.cache /tmp/*

LABEL org.opencontainers.image.source="https://github.com/rigdenlab/ABCFold" \
      org.opencontainers.image.description="ABCFold ${BACKEND:-core} image"

CMD ["abcfold", "--help"]
