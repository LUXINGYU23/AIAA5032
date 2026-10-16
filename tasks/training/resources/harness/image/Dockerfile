FROM python:3.12-bookworm@sha256:dbbe4ceb97851e2e5fa83798b239811f871cb743b259ba3563737349f6bcfaa0
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN pip install --no-cache-dir numpy==2.2.6
WORKDIR /workspace
RUN pip install --no-cache-dir --no-deps torch==2.6.0+cpu --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir torch==2.6.0+cpu
LABEL research.task="training"
