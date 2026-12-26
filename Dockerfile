# One image for both the api and frontend services (see docker-compose.yml):
# same code and dependencies, different start command per service.
#
# Python 3.12 inside the container, whatever Python runs on the host: the
# container is isolated, and 3.12 has prebuilt wheels for every dependency.
FROM python:3.12-slim

# Print logs immediately (visible in `docker compose logs`), no .pyc files.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Dependencies first: this layer is cached and rebuilt only when
# requirements.txt changes, not on every code change.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/

WORKDIR /app/src

EXPOSE 8000 8501

# Default command, used by the api service. The frontend overrides it.
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
