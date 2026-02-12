FROM python:3.11-slim

WORKDIR /app

# Install dependencies
RUN pip install --no-cache-dir fastapi uvicorn numpy requests

# Copy shared ArrayArmor (FROM docker/cpu)
COPY cpu /app/cpu

# Copy memory service code (FROM docker/memory)
COPY memory /app/memory

# Ensure Python can find /app/cpu
ENV PYTHONPATH=/app

CMD ["uvicorn", "memory.app:app", "--host", "0.0.0.0", "--port", "8021"]