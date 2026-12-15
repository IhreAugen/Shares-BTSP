"""Run all tasks sequentially from the frozen NAV sources. One Python process at a time."""
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

P=Path(__file__).resolve().parent
steps=[P.parent/'indicator_constraints_024574'/'data.py']
steps.extend(P/f'{name}.py' for name in ('panel','relaxation','calibration','replay','witness','verify_factor'))


def cpu():
    record=resource.getrusage(resource.RUSAGE_CHILDREN)
    return record.ru_utime+record.ru_stime


def run():
    logs=[]
    for script in steps:
        start=time.perf_counter()
        before=cpu()
        task=subprocess.run([sys.executable,'-B',str(script)],cwd=script.parent,capture_output=True,text=True)
        record=dict(stage=script.name,exit_code=task.returncode,cpu_seconds=round(cpu()-before,3),
                    wall_seconds=round(time.perf_counter()-start,3),stdout=task.stdout,stderr=task.stderr)
        logs.append(record)
        (P/'reproduction_log.json').write_text(json.dumps(logs,indent=2)+'\n')
        print(script.name,task.returncode,record['cpu_seconds'],'CPU s',flush=True)
        if task.returncode:print(task.stderr,flush=True)
        task.check_returncode()


if __name__=='__main__':run()
