"""Dashboard smoke test — starts Streamlit and checks the /healthz endpoint."""
import subprocess
import sys
import time

import requests


def test_dashboard_starts() -> None:
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "src/dashboard/app.py",
         "--server.headless", "true", "--server.port", "8501"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        time.sleep(10)
        r = requests.get("http://localhost:8501/healthz", timeout=5)
        assert r.status_code == 200, f"Health check returned {r.status_code}"
        print("✅ Dashboard smoke test passed")
    finally:
        proc.terminate()
        proc.wait(timeout=5)
