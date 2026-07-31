FROM python:3.11-slim

WORKDIR /app

# Install deps before copying source so this layer is cached on code-only changes.
COPY pyproject.toml .
RUN pip install --no-cache-dir hatchling \
 && pip install --no-cache-dir \
      "fastapi==0.115.12" \
      "uvicorn[standard]==0.34.3" \
      "ollama==0.4.7" \
      "pydantic==2.11.5"

COPY noteforge/ noteforge/
RUN pip install --no-cache-dir --no-deps .

EXPOSE 8000

CMD ["uvicorn", "noteforge.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
