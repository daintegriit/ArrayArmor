FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir fastapi uvicorn numpy requests mlx

# Copy shared ArrayArmor
COPY shared /app/shared
COPY cpu /app/cpu

# Copy NPU service code
COPY npu /app/npu

ENV PYTHONPATH=/app

CMD ["uvicorn", "npu.app:app", "--host", "0.0.0.0", "--port", "8022"]