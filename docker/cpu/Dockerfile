FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir fastapi uvicorn numpy requests

# Copy shared ArrayArmor
COPY shared /app/shared
COPY cpu /app/cpu

# Copy CPU service code
COPY cpu /app/cpu

ENV PYTHONPATH=/app

CMD ["uvicorn", "cpu.app:app", "--host", "0.0.0.0", "--port", "8020"]