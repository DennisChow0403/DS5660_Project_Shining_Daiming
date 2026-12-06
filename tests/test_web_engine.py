"""web/engine.js, the static site's pipeline, gives the server's results (scripts/web_parity.py on synthetic clips)."""
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NODE_MODULES = os.path.join(ROOT, "tests", "web", "node_modules", "onnxruntime-node")


@pytest.mark.skipif(shutil.which("node") is None or not os.path.isdir(NODE_MODULES),
                    reason="needs Node and `npm install` in tests/web")
def test_engine_matches_server(tmp_path):
    pytest.importorskip("onnxruntime")
    run = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "web_parity.py"), "--clips", "0",
                          "--synthetic", "4", "--keep", str(tmp_path)], capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    assert "0 differ" in run.stdout
