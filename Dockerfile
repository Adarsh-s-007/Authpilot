FROM python:3.11-slim

WORKDIR /app
RUN useradd --create-home authpilot && mkdir -p /app/data && chown authpilot /app/data

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY configs ./configs
COPY evals/golden ./evals/golden

USER authpilot
EXPOSE 8000
CMD ["authpilot", "serve", "--host", "0.0.0.0"]
