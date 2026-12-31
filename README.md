# ibis-observing
Observing logs for the IBIS sky survey project

To plan a night:

    git pull
    python planning/make_ibis_plan.py --night 2026-12-15B --filter M490
    python planning/make_ibis_plan.py --night 2027-01-05 --filter M517 --stripes SGC-6 SGC-7 NGC-7 NGC-8

This writes the plan for decbot, tables and a plot to json/. See docs/night-planning.md.
