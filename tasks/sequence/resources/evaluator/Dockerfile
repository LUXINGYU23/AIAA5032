# Optional reuse of a locally verified official-oracle dependency image.
# Record the resolved image ID in the validation report and campaign identity.
ARG ORACLE_BASE=research-sequence-base:verified
FROM ${ORACLE_BASE}
USER root
RUN sed -i 's@http://archive.ubuntu.com/ubuntu@https://mirrors.aliyun.com/ubuntu@g; s@http://security.ubuntu.com/ubuntu@https://mirrors.aliyun.com/ubuntu@g' /etc/apt/sources.list \
    && apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
ENTRYPOINT []
