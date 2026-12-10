# AI DRAFT v0 - NOT USED. See ../../Dockerfile for the audited version.
FROM python:3.11
WORKDIR /app
COPY . .
RUN pip install uv && uv sync
EXPOSE 8000
CMD ["uv", "run", "uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
