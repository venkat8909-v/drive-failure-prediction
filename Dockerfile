FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY app/ app/
COPY src/ src/
COPY config.yaml .
COPY models/ models/
COPY reports/ reports/
COPY data/processed/ data/processed/

# Hugging Face Spaces and most free hosts run containers as a non-root user.
RUN useradd -m -u 1000 appuser && chown -R appuser /app
USER appuser

# Hugging Face Spaces expects 7860; override with -e PORT=8000 elsewhere.
ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.api.main:app --host 0.0.0.0 --port ${PORT}"]
