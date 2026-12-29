FROM python:3.11-slim

WORKDIR /app
RUN useradd --create-home authpilot && mkdir -p /app/data && chown authpilot /app/data

# The dependencies come first, so that a change in the code does not install them again.
COPY pyproject.toml README.md LICENSE ./
RUN mkdir -p src/authpilot && touch src/authpilot/__init__.py && pip install --no-cache-dir .
COPY src ./src
RUN pip install --no-cache-dir --no-deps --force-reinstall .

COPY configs ./configs
COPY evals/golden ./evals/golden

USER authpilot
EXPOSE 8000
CMD ["authpilot", "serve", "--host", "0.0.0.0"]
