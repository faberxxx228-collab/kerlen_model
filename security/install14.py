import hashlib,json,subprocess,shutil,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

root=Path("models/base/InternVL3_5-14B-HF")
root.mkdir(exist_ok=True)
files=json.loads(Path("security/iv.json").read_bytes())["Data"]["Files"]
url="https://modelscope.cn/models/OpenGVLab/InternVL3_5-14B-HF/resolve/master/"
def get(task):
    name,p,i,j=task
    if p.exists() and p.stat().st_size==j-i:return
    for attempt in range(12):
        start=p.stat().st_size if p.exists() else 0
        if start==j-i:return
        if not name.endswith(".safetensors"):start=0
        cmd=["curl.exe","-fsSL","--connect-timeout","20","--max-time","1200","--speed-limit","1024","--speed-time","45","--max-filesize",str(j-i-start)]
        if name.endswith(".safetensors"):cmd+=["-r",f"{i+start}-{j-1}"]
        with p.open("ab" if start else "wb") as out:
            result=subprocess.run(cmd+[url+name],stdout=out)
        if p.stat().st_size==j-i:return
        time.sleep(2+attempt)
    raise RuntimeError(p)
def verify(p,f):
    with p.open("rb") as h:
        if hashlib.file_digest(h,"sha256").hexdigest()!=f["Sha256"]:raise ValueError(p)
    print(p.name,"SHA256 OK",flush=True)
with ThreadPoolExecutor(12) as pool:
    for f in sorted(files,key=lambda x:x["Size"]):
        name=f["Name"]
        if name.endswith((".jpg",".mp4")) or not f["Size"]:continue
        assert Path(name).name==name and name.endswith((".json",".safetensors",".md",".txt",".jinja",".gitattributes"))
        p=root/name
        if p.exists():
            verify(p,f)
            continue
        n=f["Size"]
        tag,step=(".part",80000000) if list(root.glob(name+".part*")) else (".aux",32000000)
        parts=[(name,root/(name+f"{tag}{i}"),i,min(n,i+step)) for i in range(0,n,step)]
        list(pool.map(get,parts))
        t=root/(name+".tmp")
        with t.open("wb") as out:
            for _,part,*_ in parts:
                with part.open("rb") as h:shutil.copyfileobj(h,out)
        verify(t,f)
        t.rename(p)
        for _,part,*_ in parts:part.unlink()
print("READY")
