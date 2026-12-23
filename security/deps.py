"""Online audit of public packages in the dedicated venv only."""
from importlib.metadata import distributions
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,subprocess,re

def audit(d):
    name=d.name
    version=d.version.split("+")[0]
    assert re.fullmatch(r"[a-zA-Z0-9._-]+",name+version)
    r=subprocess.run(["curl.exe","-fsSL","--retry","2",f"https://pypi.org/pypi/{name}/{version}/json"],capture_output=True)
    return dict(name=name,version=d.version,vulnerabilities=[v["id"] for v in json.loads(r.stdout)["vulnerabilities"] if not v.get("withdrawn")] if not r.returncode else None)
with ThreadPoolExecutor(5) as pool:
    entries=list(pool.map(audit,distributions()))
Path("reports/dependencies.json").write_text(json.dumps(entries,indent=2))
for e in entries:
    if e["vulnerabilities"]!=[]:print(e)
