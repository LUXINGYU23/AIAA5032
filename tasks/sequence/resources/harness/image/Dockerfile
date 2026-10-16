FROM python:3.12-bookworm@sha256:dbbe4ceb97851e2e5fa83798b239811f871cb743b259ba3563737349f6bcfaa0
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN pip install --no-cache-dir numpy==2.2.6
WORKDIR /workspace
RUN sed -i 's|http://deb.debian.org|https://mirrors.aliyun.com|g' /etc/apt/sources.list.d/debian.sources && apt-get update && apt-get install -y --no-install-recommends bedtools ca-certificates curl file git jq mafft poppler-utils ripgrep samtools seqkit && rm -rf /var/lib/apt/lists/*
COPY requirements.lock /tmp/sequence-requirements.lock
RUN pip install --no-cache-dir -r /tmp/sequence-requirements.lock
LABEL research.task="sequence"
