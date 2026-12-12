FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    UPLOAD_DIR=/tmp/uploads

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt tensorflow-cpu>=2.16.0 gunicorn>=22.0.0

COPY --chown=user:user . .
RUN mkdir -p /tmp/uploads /app/saved_models && chown -R user:user /tmp/uploads /app/saved_models

USER user
EXPOSE 7860

CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "2", "--timeout", "120", "api.index:app"]
