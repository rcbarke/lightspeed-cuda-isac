"""python -m ocudu_cuda_isac.page: the server of the live KPI page (Sprint 4.5, selector live_gui)."""

import sys

from .server import main

if __name__ == "__main__":
    sys.exit(main())
