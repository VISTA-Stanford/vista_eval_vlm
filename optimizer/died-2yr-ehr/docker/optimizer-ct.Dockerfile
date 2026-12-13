# Arm 1b's session image (agent-input ablation, Phil 2026-12-13): the text arms' image unchanged plus pillow, which the
# died-2yr-ct CT viewer needs (numpy is already there). Build the base first (run.py build-images without RECORD_ARM).
ARG CLAUDE_CODE_VERSION=2.1.307
FROM alo-died-2yr-ehr-optimizer:${CLAUDE_CODE_VERSION}
USER root
COPY requirements-ct.txt /tmp/requirements-ct.txt
RUN pip3 install --no-cache-dir --break-system-packages -r /tmp/requirements-ct.txt && rm /tmp/requirements-ct.txt
USER 1000:1000
