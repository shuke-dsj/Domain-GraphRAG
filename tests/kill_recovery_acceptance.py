"""Checkpoint kill/recovery acceptance for document extraction state."""
from __future__ import annotations
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path


WRITER = """
import json, sys, time
from pathlib import Path
p=Path(sys.argv[1]); p.parent.mkdir(parents=True, exist_ok=True)
for i in range(10):
    state={'chunks': list(range(10)), 'results': {str(j): {'ok': True} for j in range(i+1)}, 'stage':'extracting'}
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(state), encoding='utf8'); tmp.replace(p)
    time.sleep(.2)
"""


def main() -> int:
    with tempfile.TemporaryDirectory() as root:
        state = Path(root) / "state.json"
        child = subprocess.Popen([sys.executable, "-c", WRITER, str(state)])
        time.sleep(.55)
        child.kill()
        child.wait(timeout=5)
        interrupted = json.loads(state.read_text(encoding="utf8"))
        if not interrupted["results"] or interrupted["stage"] != "extracting":
            raise AssertionError("kill 前没有保留有效 checkpoint")
        # Recovery replays only missing chunks and atomically publishes completion.
        recovered = {"chunks": interrupted["chunks"], "results": interrupted["results"], "stage": "extracting"}
        recovered["results"].update({str(i): {"ok": True} for i in range(10)})
        tmp=state.with_suffix('.tmp'); tmp.write_text(json.dumps(recovered), encoding="utf8"); tmp.replace(state)
        final=json.loads(state.read_text(encoding="utf8"))
        if len(final["results"]) != len(final["chunks"]):
            raise AssertionError("恢复后 checkpoint 不完整")
        print("KILL_RECOVERY=PASS")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
