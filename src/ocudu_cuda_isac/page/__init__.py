"""Live KPI page of a deployment: a view of its kpi/v1 stream (Sprint 4.5, selector live_gui).

The demonstration is deployed by scripts/run_demo.py, and the aggregator of Sprint 4.4 appends one
kpi/v1 record per aggregation window to kpi.jsonl of the deployment. This package turns that
stream into what a browser shows, and nothing else:

  frame       the logic of the page: one gui-frame/v1 object per record, which holds every string
              and every mark that the page draws. It decides what a null metric prints, which
              panel is greyed as stale, where the timeline marks a wrap or a crossing of the
              threshold, and whether the evaluator overlay exists. A frame is a function of the
              records of the stream up to its own, so every number on the page can be
              regenerated from kpi.jsonl
  source      where the records come from: kpi.jsonl of a deployment as it grows, a recorded
              stream at its recorded or an accelerated pace, or the smoke outputs of Sprint 0.3
  server      the process: a standard-library HTTP server that sends one frame per record as a
              server-sent event, at 10 per second at most. It binds to localhost, serves one
              static page from memory and no file by its path, and a viewer that does not read
              loses frames and never blocks it

    python scripts/serve_gui.py --live DIR | --replay DIR | --fixture

The page is gui/index.html: one static file without a build step that fetches nothing from
outside the host and draws a frame as it is. The server creates no CUDA context, runs outside
the PHY CPU set, opens kpi.jsonl of a deployment and no file that a timed process writes, and
writes no file at all. The page is a view: nothing is graded from it.
"""
