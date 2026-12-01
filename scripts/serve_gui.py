#!/usr/bin/env python3
"""Server of the live KPI page (Sprint 4.5, selector live_gui): frames of a kpi/v1 stream as server-sent events.

    python scripts/serve_gui.py --live results/runs/<deployment>      a deployment as it runs
    python scripts/serve_gui.py --replay results/runs/<deployment>    a finished one, at its recorded pace
    python scripts/serve_gui.py --replay FILE.jsonl --speed 4         a recorded stream, four times as fast
    python scripts/serve_gui.py --fixture                             the smoke outputs of Sprint 0.3

Then open http://127.0.0.1:8765/ on this host, or from a second machine through an SSH tunnel:

    ssh -N -L 8765:127.0.0.1:8765 <this host>                         and open http://127.0.0.1:8765/?viewer=remote

The page is gui/index.html, one static file. The server reads kpi.jsonl of the deployment and
no file that a timed process writes, writes no file, holds no CUDA context and binds to
localhost. A recording wraps from its last record to its first unless --operation test is given.
The process is that of the package: src/ocudu_cuda_isac/page/server.py holds what it does, with
frame.py, the logic of the page, and source.py, where its records come from.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ocudu_cuda_isac.page.server import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
