import json, hashlib, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
root=Path("models/base/Qwen3.5-4B-Base")
root.mkdir(exist_ok=True)
def fetch(f):
    name=f["Name"]
    assert Path(name).name==name and name.endswith((".json",".safetensors",".md",".txt","LICENSE",".gitattributes"))
    p=root/name
    t=p.with_suffix(p.suffix+".part")
    if not p.exists() and "--verify" not in sys.argv and (not t.exists() or t.stat().st_size<f["Size"]):
        subprocess.run(["curl.exe","-fsSL","--retry","5","-C","-","https://modelscope.cn/models/Qwen/Qwen3.5-4B-Base/resolve/master/"+name,"-o",str(t)],check=True)
    src=p if p.exists() or "--verify" in sys.argv else t
    with src.open("rb") as h:
        if hashlib.file_digest(h,"sha256").hexdigest()!=f["Sha256"]: raise ValueError(name)
    if src==t:t.rename(p)
    print(name,"OK",flush=True)
with ThreadPoolExecutor(4) as pool:
    list(pool.map(fetch,json.loads(Path("security/base.json").read_bytes())["Data"]["Files"]))
