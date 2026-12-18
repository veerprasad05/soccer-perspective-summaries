"""Submit or resume the final-study dependency graph on Insomnia."""
import argparse
import fcntl
import os
import subprocess

from ..data.common import atomic_json
from ..prompt_pilot import load
from . import __main__ as worker
from .design import ROOT

# One fixture per task. Array concurrency also bounds simultaneous API calls.
STAGES = [
    ("smoke",1,"gpu","00:30:00"), ("gen-dev",50,"gpu","02:00:00"),
    ("merge-dev",1,"cpu","00:30:00"), ("score-dev",50,"cpu","04:00:00"),
    ("report-dev",1,"cpu","02:00:00"), ("prepare-test",1,"cpu","00:30:00"),
    ("gen-test",49,"gpu","01:00:00"), ("merge-test",1,"cpu","00:30:00"),
    ("score-test",49,"cpu","02:00:00"), ("report-test",1,"cpu","00:30:00"),
]


def marker(root,stage,i):
    return root/"done"/f"{stage}-{i}"


def submit(root, dry_run=False, call=subprocess.check_output):
    info = worker.execute("inventory",root)
    print("Development: 5,600 main rows + 270 diagnostics. Held-out: at most 980 rows.")
    print(f"Upper bound before exact-text deduplication: {2*(info['rows']+980)+30:,} judge requests "
          "(stance, result extraction and 30 claim audits).")
    print(" -> ".join(stage for stage,*_ in STAGES))
    if dry_run:
        return
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Export OPENAI_API_KEY in the submission environment for the CPU judge jobs")
    root.mkdir(parents=True,exist_ok=True)
    with (root/"submission.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state_path = root/"jobs.json"
        state = load(state_path) if state_path.exists() else {}
        if not (root/"study.json").exists() or not state:
            info = worker.execute("prepare-dev",root)
            atomic_json(root/"generation-indices.json",info["pending"])
        else:
            from .design import Study
            if Study().signature != load(root/"study.json")["signature"]:
                raise ValueError("Existing queue uses a different study configuration")
        generation_indices = load(root/"generation-indices.json")
        predecessor = None
        dependency_needed = False
        for stage,count,resource,limit in STAGES:
            indices = generation_indices if stage == "gen-dev" else range(count)
            if not indices:
                continue
            missing = [i for i in indices if not marker(root,stage,i).exists()]
            old = state.get(stage,{})
            if not missing:
                predecessor = old.get("job_id")
                dependency_needed = False
                continue
            if old and old["dependency"]==predecessor and active_id(call,old["job_id"]):
                print(stage,old["job_id"],"already queued")
                predecessor = old["job_id"]
                dependency_needed = True
                continue
            args = ["sbatch","--parsable","-A","edu","-p","short","--kill-on-invalid-dep=yes",
                    "--time="+limit,"--job-name=final-"+stage,"--export=ALL",
                    "--output="+str(root/"slurm-%A_%a.out")]
            if resource=="gpu":
                args.extend(["--gres=gpu:A6000:1","--mem=64G","--cpus-per-task=4"])
            else:
                args.extend(["--mem=8G","--cpus-per-task=1"])
            if dependency_needed:
                args.append("--dependency=afterok:"+predecessor)
            if count>1:
                args.append("--array="+",".join(map(str,missing))+("%2" if resource=="gpu" else "%4"))
            job_id = call([*args,"jobs/final-study.sbatch",stage,str(root)],text=True).strip().split(";")[0]
            if not job_id.isdigit():
                raise ValueError(f"Unexpected sbatch output: {job_id}")
            state[stage] = dict(job_id=job_id,dependency=predecessor,indices=missing)
            atomic_json(state_path,state)
            predecessor = job_id
            dependency_needed = True
            print(stage,job_id,flush=True)


def active_id(call,job_id):
    # Query by user so a completed/expired ID is simply absent.
    rows = call(["squeue","--noheader","--user",os.environ["USER"],"--format=%F"],text=True)
    return job_id in rows.split()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run",action="store_true")
    args = parser.parse_args()
    submit(ROOT,args.dry_run)


if __name__=="__main__":
    main()
