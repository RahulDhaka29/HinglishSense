
"""Prepare HinglishSense for cloud deployment."""

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_command(arguments):

    subprocess.run(
        [sys.executable, *arguments],
        cwd=PROJECT_ROOT,
        check=True,
    )


def main():

    print("=" * 65)
    print("HINGLISHSENSE - DEPLOYMENT BUILD")
    print("=" * 65)

    # Restore the exact original model weights.
    run_command([
        "-m",
        "deployment.download_models",
    ])

    # Confirm required artifacts are available.
    run_command([
        "-m",
        "webapp.config",
    ])

    # Verify application source code.
    run_command([
        "-m",
        "compileall",
        "-q",
        "app.py",
        "webapp",
    ])

    # Verify Flask startup without loading models.
    run_command([
        "-c",
        "from app import app; print(app.url_map)",
    ])

    print("\nDEPLOYMENT BUILD: PASS")


if __name__ == "__main__":
    main()
