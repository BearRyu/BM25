"""Reproduce quality selection and the synchronized CUDA timing study."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("all","quality","timing"),nargs="?",default="all")
    cli.add_argument("--data",type=Path,default=ROOT/"data"/"generated")
    cli.add_argument("--out",type=Path,default=ROOT/"runs"/"reproduction"/"results",
                     help="New directory for a fresh quality selection and test")
    cli.add_argument("--work",type=Path,help="Hidden-state cache for separately timed projection calls")
    cli.add_argument("--model-path",type=Path,help="Local folder for the pinned pretrained Qwen snapshot")
    args=cli.parse_args()
    out=args.out.resolve()
    work=args.work.resolve() if args.work else out.parent/(out.name+"_work")
    logs=work/"logs"
    logs.mkdir(exist_ok=True,parents=True)
    stages={"quality":("score_quality.py",),"timing":("benchmark_study.py",),
            "all":("score_quality.py","benchmark_study.py")}[args.stage]
    child_env={**os.environ,"PYTHONIOENCODING":"utf-8","HF_HUB_DISABLE_PROGRESS_BARS":"1",
               "TRANSFORMERS_VERBOSITY":"error","HF_HUB_OFFLINE":"1"}
    for script in stages:
        command=[sys.executable,"-u",str(ROOT/"scripts"/script),"--data",str(args.data.resolve()),
                 "--out",str(out),"--work",str(work)]
        if args.model_path:command.extend(("--model-path",str(args.model_path.resolve())))
        with (logs/(Path(script).stem+".log")).open("w",encoding="utf-8") as log:
            process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                     encoding="utf-8",errors="replace",env=child_env)
            assert process.stdout is not None
            for line in process.stdout:
                print(line,end="",flush=True)
                log.write(line)
            if process.wait():raise SystemExit(process.returncode)


if __name__=="__main__":
    main()
