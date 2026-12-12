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
RUN useradd --uid 10001 --user-group --create-home --home-dir /workspace/outputs --no-log-init graft
ENV HOME=/workspace/outputs
USER graft
CMD ["python", "scripts/train.py", "compute=smoke", "model=efficient", "task=recall", "output_dir=outputs/smoke"]
