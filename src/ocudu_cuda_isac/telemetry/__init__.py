"""KPI stream of a deployment: derived, windowed and read-only (Sprint 4.4, selector kpi_stream).

The demonstration is deployed by scripts/run_demo.py as a loop of visits. This package follows
one deployment for its lifetime, in either operation, and appends one kpi/v1 record per
aggregation window to one file, kpi.jsonl:

  kpi         the record, its kinds, states and phases, the numbers of a KPI, the settings of a
              feed, the reader of a stream and the comparison of its counts with a scorecard
  visit       the KPIs of one visit, counted from its raw files line by line, under the names of
              the scorecard
  feed        the feed: what a record holds at a tick, which value is live, which is held from a
              finished visit with its age, which is off, and when the feed is stale
  follow      the two sources of a feed: a deployment directory as it grows, and a finished
              deployment on its recorded times
  samplers    the host: GPU, MPS clients, load on the PHY CPU set, memory and temperature

    python -m ocudu_cuda_isac.telemetry --run-dir DIR

The stream is derived. No gate grades from it, and its counts must equal the scorecard of every
visit. The aggregator creates no CUDA context, opens the deployment directory read-only apart
from its own file, and imports the standard library and nothing else of this checkout.
"""
