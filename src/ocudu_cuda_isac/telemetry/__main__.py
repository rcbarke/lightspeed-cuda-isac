"""python -m ocudu_cuda_isac.telemetry: the aggregator of a deployment (Sprint 4.4, selector kpi_stream)."""

import sys

from .aggregator import main

if __name__ == "__main__":
    sys.exit(main())
