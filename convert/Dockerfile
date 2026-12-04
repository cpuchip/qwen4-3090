# H66 converter: llama.cpp b12973's convert_hf_to_gguf.py with CPU torch. Built with network; run with --network none as uid 1000.
FROM ubuntu:24.04@sha256:fe81560990fae86dc4743202b2cb4d3df98d0bcf949173cecef15ce1127ef852
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates && rm -rf /var/lib/apt/lists/*
COPY src /opt/llama
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir -r /opt/llama/requirements/requirements-convert_hf_to_gguf.txt && /opt/venv/bin/pip install --no-cache-dir /opt/llama/gguf-py && /opt/venv/bin/pip freeze > /opt/pip-freeze.txt
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /opt/llama
ENTRYPOINT ["python3", "/opt/llama/convert_hf_to_gguf.py"]
