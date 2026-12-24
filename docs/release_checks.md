# Checking BUCEX 1.0.1

Run from the root of the extracted project in an environment with the research dependencies installed.

```bash
export PYTHONPATH="$PWD/src"
export MPLBACKEND=Agg
python -m unittest discover -s tests -v
bash run_paper.sh smoke
bash run_paper.sh plan
```

The tests cover the joint Gaussian conditional against a dense analytical calculation, deterministic transitions and GEV slopes for both tails against numerical quadrature. Further tests cover separate chain streams, archives with different timestamp resolutions, changes to observations and dates, fitted components, forecasting and configuration. The calendar check uses the private CSV and skips when it is absent.

For a short execution check of all 39 tasks, run

```bash
python -m research.paper --profile smoke --workers 1 --jobs 2 --output results
```

The smoke profile uses two short chains. Its estimates are unsuitable for inference. The production run has its own output directories. Check the diagnostics of the production runs before using their figures or estimates in a manuscript.
