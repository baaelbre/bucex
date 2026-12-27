"""Lightweight Slurm control for UGent. Uses only Python's standard library."""
import argparse
import collections
import datetime
import fcntl
import getpass
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from research.trends.plan import settings,jobs
from research.trends.storage import complete,signature
SPEC,CONFIG = settings()
TASKS = {j.path:j for j in jobs(SPEC,CONFIG)}
PATHS = list(TASKS)
OUT = BASE/"results_110"
LOGS = BASE/"skiddo_logs"
BUNDLE = OUT/"paper"/"plots"/"uccle_110_figures.zip"
COUNT=len(PATHS)
TAG="bx110_"+hashlib.sha256(str(BASE).encode()).hexdigest()[:7]


def finished(name):
    job=TASKS[name]
    return complete(OUT/'paper'/name,job,signature(job,CONFIG,SPEC,'paper'),verify=True)


def queue():
    p = subprocess.run(["squeue", "-M", "skiddo", "-u", os.environ.get("USER") or getpass.getuser(),
                        "-n", TAG, "--noheader", "--array", "-o", "%i %T %M %R"],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if p.returncode:
        raise RuntimeError("squeue failed: " + p.stderr.strip())
    return [s.strip() for s in p.stdout.splitlines()
            if s.strip() and not s.strip().upper().startswith("CLUSTER:")]


def storage():
    if OUT.is_symlink() and not OUT.exists():
        sys.exit("Results link has a missing destination. Check the scratch mount before resuming.")
    if not OUT.exists():
        # A VO directory can have a larger allocation than private scratch.
        volume = os.environ.get("BUCEX_STORAGE") or os.environ.get("VSC_SCRATCH_VO_USER")
        if not volume and os.environ.get("VSC_SCRATCH_VO"):
            volume = str(Path(os.environ["VSC_SCRATCH_VO"]) / (os.environ.get("USER") or getpass.getuser()))
        if volume:
            dest = Path(volume).expanduser().resolve() / TAG
            dest.mkdir(parents=True, exist_ok=True)
            OUT.symlink_to(dest, target_is_directory=True)
        else:
            print("No VO scratch variable. Using the project filesystem.")
            OUT.mkdir()
    print("Fits and diagnostics", OUT.resolve())
    print("Allow about",120,"GB including temporary writes.")
    print("Manuscript bundle", BUNDLE)


def job(stage, args, index=None, preceding=None):
    info = {"check":(4, "8G", "00:30:00"), "array":(4, args.memory, args.wall),
            "report":(1, "32G", "06:00:00"), "figures":(1,"32G","06:00:00")}
    cpus,mem,wall = info[stage]
    logfile = LOGS/("fit_%A_%a.log" if stage=="array" else stage+"_%j.log")
    cmd = ["sbatch","-M","skiddo","--parsable","--job-name="+TAG,
           "--nodes=1","--ntasks=1","--cpus-per-task="+str(cpus),
           "--mem="+mem,"--time="+wall,"--chdir="+str(BASE),
           "--output="+str(logfile),"--open-mode=append","--export=ALL"]
    if os.environ.get("BUCEX_ACCOUNT"):
        cmd += ["--account="+os.environ["BUCEX_ACCOUNT"]]
    if preceding:
        cmd += ["--dependency=afterok:"+preceding, "--kill-on-invalid-dep=yes"]
    if index:
        spec = f"1-{COUNT}" if len(index)==COUNT else ",".join(map(str,index))
        cmd += ["--array="+spec+"%"+str(min(len(index),args.limit))]
    cmd += [str(BASE/"hpc/job.sh"), stage, str(BASE)]
    return cmd


def last_line(path):
    if not path.is_file():
        return "awaiting log"
    with path.open("rb") as f:
        f.seek(max(0,path.stat().st_size-8192))
        lines=f.read().decode("utf-8","replace").strip().splitlines()
    return lines[-1][-225:] if lines else "starting"


def status():
    print("Slurm job name",TAG)
    if OUT.exists():
        print("Storage", OUT.resolve())
    done = [finished(n) for n in PATHS]
    print(f"{sum(done)}/{COUNT} fit exports verified")
    for stage in ("check","array","report","figures"):
        logs=sorted(LOGS.glob(("fit" if stage=="array" else stage)+"_*.log"),
                    key=lambda p:p.stat().st_mtime,reverse=True)
        if stage != "array":
            if logs:
                print(logs[0].name, last_line(logs[0]))
            continue
        for i in (1,26,31):
            found=next((x for x in logs if x.stem.endswith("_"+str(i))), None)
            print(PATHS[i-1],last_line(found) if found else "waiting")
    if BUNDLE.is_file():
        print("Summary" if all(done) else "Previous summary, rerun after completion", BUNDLE)
    if not shutil.which("squeue"):
        print("squeue unavailable. Counts above are from files.")
        return
    rows=queue()
    if not rows:
        print("No active jobs for this project.")
        if (not all(done) or not BUNDLE.is_file()) and (LOGS/"jobs.tsv").exists():
            print("Inspect",LOGS,"and use the missing command before resuming.")
        return
    counts=collections.Counter(row.split()[1] for row in rows if len(row.split())>=2)
    print("Queue",dict(counts))
    print("\n".join(rows))


def submit(args, dry=False):
    if not dry:
        if not shutil.which("sbatch") or not shutil.which("squeue"):
            sys.exit("Load the UGent Skiddo cluster environment first.")
        if queue():
            sys.exit("This project already has active Slurm jobs. Use the status command.")
        if args.action=="submit" and (LOGS/"jobs.tsv").exists():
            sys.exit("Previous submissions found. Use status or resume.")
        if BUNDLE.is_file() and args.action=="submit":
            sys.exit("The output bundle already exists. Use report to regenerate deliberately.")
        storage()
    todo = [i for i,path in enumerate(PATHS,1) if not finished(path)]
    if args.action in ("report","figures") and todo:
        sys.exit("Incomplete fits. Use resume.")
    if args.action=="figures":
        steps=["figures"]
    elif args.action=="report" or not todo:
        steps=["report"]
    else:
        steps=["check","array","report"]
    if args.action!="figures":
        print(f"{len(todo)} pending fits. Up to {min(len(todo),args.limit)} concurrent tasks, four CPUs each.")
    previous = None
    for stage in steps:
        cmd = job(stage,args,todo if stage=="array" else None,previous)
        if dry:
            print(" ".join(shlex.quote(x) for x in cmd))
            previous="<"+stage+"-id>"
            continue
        # Save each accepted job ID before the next submission. Never poll for
        # a long run or require the login connection to stay open.
        proc=subprocess.run(cmd,stdout=subprocess.PIPE,universal_newlines=True)
        if proc.returncode:
            sys.exit(f"Submission of {stage} failed. Earlier accepted jobs are recorded in {LOGS}/jobs.tsv.")
        ident=proc.stdout.strip().splitlines()[-1].split(";")[0]
        if not ident.isdigit():
            sys.exit(f"Unexpected Slurm response {proc.stdout!r}. Check squeue before resubmitting.")
        with (LOGS/"jobs.tsv").open("a") as f:
            f.write(f"{datetime.datetime.now().isoformat()}\t{stage}\t{ident}\t{TAG}\n")
        print(f"{stage} submitted as {ident}",flush=True)
        previous=ident
    if not dry:
        print("Slurm has the submissions. Use the status command for this study")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("plan","submit","status","missing","resume","report","figures"))
    p.add_argument("--limit",type=int,default=6,help=f"Simultaneous fit requests (1 to {COUNT})")
    p.add_argument("--memory",default="20G",help="Slurm memory per four-chain fit")
    p.add_argument("--wall",default="12:00:00",help="Walltime per fit")
    a=p.parse_args()
    if not 1<=a.limit<=COUNT:
        p.error(f"--limit must be in 1..{COUNT}")
    if a.action=="status":
        status()
    elif a.action in ("plan","missing"):
        for i,folder in enumerate(PATHS,1):
            if a.action=="plan" or not finished(folder):
                print(f"{i:2d}  {folder}")
        if a.action=="plan":
            submit(a,dry=True)
    else:
        LOGS.mkdir(exist_ok=True)
        with (LOGS/"submit.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            submit(a)


if __name__=="__main__":
    try:
        main()
    except (OSError,RuntimeError) as exc:
        sys.exit(str(exc))
