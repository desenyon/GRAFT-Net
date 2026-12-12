FROM python:3.11-slim

ENV OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
WORKDIR /workspace

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN python -m pip install --no-cache-dir -c requirements.txt . && python -m pip check

COPY configs/ ./configs/
COPY scripts/ ./scripts/
RUN mkdir outputs && chown 10001:10001 outputs
ENV HOME=/workspace/outputs
USER 10001:10001
CMD ["python", "scripts/train.py", "compute=smoke", "model=efficient", "task=recall", "output_dir=outputs/smoke"]
