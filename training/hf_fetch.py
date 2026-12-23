from pathlib import Path
import json,sys,hashlib,subprocess
from concurrent.futures import ThreadPoolExecutor
root=Path("docs/hf001")
def fetch(arg):
    ds,idx,name=arg.split(":")
    out=Path("datasets/hf001")/name
    m=root/(name+".meta.json")
    def curl(url,p):
        subprocess.run(["curl.exe","-fsSL","--retry","3","--max-time","500",url,"-o",str(p)],check=True)
    curl("https://huggingface.co/api/datasets/"+ds+"?blobs=true",m)
    data=json.loads(m.read_bytes())
    url="https://huggingface.co/datasets/"+ds+"/resolve/"+data["sha"]+"/"
    f=data["siblings"][int(idx)]
    print(ds,f["rfilename"],f["size"],data["cardData"].get("license"),flush=True)
    curl(url+"README.md",root/(name+".md"))
    if not out.exists():curl(url+f["rfilename"],out)
    with out.open("rb") as h:digest=hashlib.file_digest(h,"sha256").hexdigest()
    if digest!=f["lfs"]["sha256"]:raise ValueError(name)
    print("verified",name,flush=True)
with ThreadPoolExecutor(5) as pool:list(pool.map(fetch,sys.argv[1:]))

