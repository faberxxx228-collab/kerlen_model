"""Run local module, sampling process TCP/UDP endpoints without recording payloads."""
import subprocess,sys,time,psutil,json
p=subprocess.Popen([sys.executable,"-u","-m",*sys.argv[1:]])
proc=psutil.Process(p.pid)
samples=0
hits=set()
errors=0
while p.poll() is None:
    try:
        for c in proc.net_connections(kind="inet"):
            hits.add(str((c.status,c.raddr)))
        samples+=1
    except psutil.NoSuchProcess:break
    except psutil.AccessDenied:errors+=1
    time.sleep(.25)
with open("logs/connections.jsonl","a") as out:
    print(json.dumps(dict(module=sys.argv[1],pid=p.pid,samples=samples,hits=sorted(hits),errors=errors,exit=p.returncode)),file=out)
sys.exit(p.returncode)
