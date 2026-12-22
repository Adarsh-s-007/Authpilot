import os
import subprocess
import sys

SCRIPT = """
import typer
from authpilot.cli import app

@app.command()
def bullet():
    typer.echo("\\u25e6 AHI \\u2265 15")

app(["bullet"])
"""


def test_policy_symbols_survive_redirected_output():
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT],
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "cp1252"},
    )
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    assert result.stdout.decode("utf-8").strip() == "\u25e6 AHI \u2265 15"
