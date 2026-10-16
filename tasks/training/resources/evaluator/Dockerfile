FROM python:3.12-bookworm
WORKDIR /work
COPY tasks/training/resources/evaluator/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
# Warm the pinned upstream attention kernel cache on a compatible CUDA build host
# before using this image with network disabled. See docs/tasks.md.
ENV HF_HOME=/opt/kernel-cache
COPY tasks/training/reference /opt/reference
