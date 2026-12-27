# Running BUCEX 1.1.0 on UGent Skiddo

Upload the private project ZIP to your working directory. Use a fresh project directory for this release. The controller starts the complete study from the seasonal data and has no import option for earlier studies.

```bash
module swap cluster/skiddo
unzip -n bucex-1.1.0.zip
cd bucex-1.1.0
bash skiddo.sh plan
bash skiddo.sh submit --limit 6
bash skiddo.sh status
```

The private archive contains the seasonal data. In the public source tree, supply the authorised seasonal CSV first. The plan is a dry run. The controller uses only the Python standard library on the login node. Submission schedules a preflight, the 31-task array and a dependent report. The array requests four CPUs, 20 GB and twelve hours per task. The report requests one CPU and 32 GB. Six simultaneous tasks use up to 24 CPUs. The terminal can be closed after Slurm returns its job IDs.

## Monitor or resume

```bash
bash skiddo.sh status
bash skiddo.sh missing
cat skiddo_logs/jobs.tsv
```

If an array task failed, inspect the corresponding `skiddo_logs/fit_JOB_TASK.log`. After correcting the cause and once the previous jobs have stopped, resume the incomplete tasks.

```bash
bash skiddo.sh resume --limit 6
```

The controller checks for active jobs from this project and verifies completion records. Resume stays in the same 1.1.0 results directory. To change resources for restarted tasks, add e.g. `--wall 18:00:00 --memory 28G`.

## Rebuild outputs

```bash
bash skiddo.sh report
```

The report only reads completed 1.1.0 fits and regenerates tables, diagnostics and figures. For figures alone, once comparison tables exist, use `bash skiddo.sh figures`.

Download the following two files after the report completes.

- `results_110/paper/bucex110_trends_paper.zip`
- `results_110/paper/plots/uccle_110_figures.zip`

Keep the original results directory if you intend to recompute draw-dependent summaries. The full posterior fits are large. The controller uses VO scratch when available and creates a project link called `results_110`. For a persistent location, set `BUCEX_STORAGE` to a directory with adequate space before the first submission. Check the printed location and available quota. Allow roughly 120 GB, with additional headroom if you run other experiments. Preserve results before automatic scratch cleanup.

## Site settings

The job script loads the Skiddo cluster, SciPy-bundle/2025.06-gfbf-2025a and matplotlib/3.10.3-gfbf-2025a. The release includes a vendored threadpoolctl with its licence. Override the module names through `BUCEX_SCIPY` and `BUCEX_MPL` if needed. A configured Python executable may instead be supplied via `BUCEX_PYTHON`. Set `BUCEX_ACCOUNT` if your allocation requires it. All settings must be available to the compute nodes.

