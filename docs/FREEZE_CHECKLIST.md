# Freezing the pre-registration (do this ONCE, before the real run)

The runner refuses to touch real data until this is done. Freezing means: every choice that could be
tuned after seeing results is written down first, with a timestamp nobody can change.

1. Make sure no real-market result has been viewed (docs/EXPLORATION_LOG.md must say so).
2. In `config/prereg.yaml` fill `frozen_parameters` by copying the values from `config/params.yaml`
   (selection, walk_forward, strategy, gate, run) and the metrics/tests lists, then change
   `status: draft` to `status: frozen`. Remove any PROPOSED/TODO comments you have resolved.
3. Check the data is final: `results/data_quality.csv` reviewed, `results/adjustment_audit.csv` reviewed,
   every flagged jump has a verdict in `data/universe/data_events.csv` (no `pending` for relevant symbols).
4. Run `python -m pytest -q` (all green) and `python scripts/run_walkforward.py --synthetic` (completes).
5. Commit and tag:
       git add -A
       git commit -m "Freeze pre-registration v1"
       git tag prereg-v1
       git push
       git push --tags
6. Run the real experiment once:
       python scripts/run_walkforward.py
   Results go to `results/wf/`; the run is appended to `docs/RUN_LOG.md` with the config hash.
7. Anything you change afterwards is a deviation: write it in docs/EXPLORATION_LOG.md and report it in the paper.
