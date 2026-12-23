import subprocess,json,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
def chunk(task):
    p,start,end=task
    if not p.exists() or p.stat().st_size!=end-start:
        subprocess.run(["curl.exe","-fsSL","--retry","6","--max-time","360","-r",f"{start}-{end-1}","https://modelscope.cn/models/Qwen/Qwen3.5-4B-Base/resolve/master/"+p.name.split(".part")[0],"-o",str(p)],check=True)
    assert p.stat().st_size==end-start
jobs={}
for f in json.loads(Path("security/base.json").read_bytes())["Data"]["Files"]:
    if f["Size"]<10**9: continue
    p=Path("models/base/Qwen3.5-4B-Base")/f["Name"]
    if p.exists():continue
    t=Path(str(p)+".part")
    t.touch()
    jobs[t]=[(Path(str(t)+str(i)),i,min(i+100000000,f["Size"])) for i in range(t.stat().st_size,f["Size"],100000000)]
with ThreadPoolExecutor(12) as pool:
    list(pool.map(chunk,sum(jobs.values(),[])))
for t,parts in jobs.items():
    with t.open("ab") as out:
        for p,*_ in parts:
            with p.open("rb") as h:shutil.copyfileobj(h,out)
import fetch
