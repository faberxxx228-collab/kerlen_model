import os,sys,time,json
from pathlib import Path
for k in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","HF_HUB_DISABLE_TELEMETRY","DO_NOT_TRACK"):
    os.environ[k]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"

def guard(event,args):
    if event in ("socket.connect","socket.sendto","socket.getaddrinfo"):
        with open("logs/network.jsonl","a") as f:f.write(json.dumps([os.getpid(),event,time.time()])+"\n")
        raise PermissionError(event)
sys.addaudithook(guard)
import torch,av,numpy as np
from PIL import Image
from transformers import AutoProcessor,Qwen3_5ForConditionalGeneration,BitsAndBytesConfig
from training.data import media
BASE="models/base/Qwen3.5-4B-Base"
def config(path="configs/smoke.json"):
    c=json.loads(Path(path).read_text("utf-8-sig"))
    assert c["frames"]>=2 and c["pixels"]>=65536 and c["accum"]>0
    return c

def load(c,adapter=None,*,verbose=True):
    if not torch.cuda.is_available():raise RuntimeError("CUDA required")
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    kw=dict(local_files_only=True,trust_remote_code=False)
    proc=AutoProcessor.from_pretrained(BASE,**kw)
    proc.image_processor.size={"shortest_edge":65536,"longest_edge":c["pixels"]}
    proc.video_processor.size={"shortest_edge":4096,"longest_edge":c["pixels"]*c["frames"]}
    if c["quant4"]:
        kw["quantization_config"]=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype,llm_int8_skip_modules=["visual","lm_head"])
    m=Qwen3_5ForConditionalGeneration.from_pretrained(BASE,device_map={"":0},dtype=dtype,use_kernels=False,use_safetensors=True,**kw)
    if adapter:
        from peft import PeftModel
        m=PeftModel.from_pretrained(m,adapter,local_files_only=True)
    if verbose:print(torch.cuda.get_device_name(),dtype,"4bit",getattr(m,"is_loaded_in_4bit",False),flush=True)
    return m.eval(),proc

def encode(proc,r,c,train=False,chat=False):
    kw={}
    prefix=""
    if "file" in r:
        p=r["file"] if isinstance(r["file"],Path) and not train else media(r)
        if r["kind"]=="video":
            with av.open(str(p),options={"protocol_whitelist":"file"}) as v:
                stream=v.streams.video[0]
                fps=float(stream.average_rate or 2)
                total=stream.frames or sum(1 for _ in v.decode(video=0))
            if total<2:raise ValueError("short video")
            ids=np.linspace(0,total-1,min(total,c["frames"]),dtype=int).tolist()
            with av.open(str(p),options={"protocol_whitelist":"file"}) as v:
                frames=[f.to_ndarray(format="rgb24") for i,f in enumerate(v.decode(video=0)) if i in ids]
            kw.update(cap_pixels_per_frame=True,videos=[np.stack(frames)],do_sample_frames=False,
                      video_metadata=[dict(total_num_frames=total,fps=fps,frames_indices=ids)])
            prefix="<|vision_start|><|video_pad|><|vision_end|>"
        else:
            with Image.open(p) as im:kw["images"]=[im.convert("RGB")]
            prefix="<|vision_start|><|image_pad|><|vision_end|>"
    text=r["q"].replace("{{MEDIA}}",prefix,1) if (not train or r.get("formatted")) and "{{MEDIA}}" in r["q"] else prefix+r["q"]
    if (train and not r.get("formatted")) or chat:text="<|im_start|>user\n"+text+"<|im_end|>\n<|im_start|>assistant\n"
    x=proc(text=[text],return_tensors="pt",**kw)
    if train:
        y=torch.tensor([proc.tokenizer.encode(r["a"]+"<|im_end|>",add_special_tokens=False)])
        x["labels"]=torch.cat([torch.full_like(x.input_ids,-100),y],1)
        for k in ("input_ids","attention_mask","mm_token_type_ids","token_type_ids"):
            if k in x:
                tail=y if k=="input_ids" else torch.full_like(y,int(k=="attention_mask"))
                x[k]=torch.cat([x[k],tail],1)
    if x.input_ids.size(1)>c["context"]:raise ValueError("context exceeded")
    return x.to("cuda")

@torch.inference_mode()
def generate(m,proc,r,c,n,chat=False,streamer=None):
    x=encode(proc,r,c,chat=chat)
    size=x.input_ids.size(1)
    if size>=c["context"]:raise ValueError("no room for generation")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    eos=[248044,proc.tokenizer.convert_tokens_to_ids("<|im_end|>")]
    max_tokens=min(c.get("auto_limit",n),c["context"]-size)
    chunks=[]
    offset=0
    while offset<max_tokens:
        budget=min(n if not chunks else max(1024,n),max_tokens-offset)
        part=m.generate(**x,streamer=streamer,max_new_tokens=budget,do_sample=False,
            pad_token_id=proc.tokenizer.eos_token_id,eos_token_id=eos)[0,size+offset:]
        chunks.append(part)
        offset+=len(part)
        if not len(part) or part[-1].item() in eos or offset>=max_tokens:break
        for key in ("input_ids","attention_mask","mm_token_type_ids","token_type_ids"):
            if key in x:
                tail=part if key=="input_ids" else torch.full_like(part,int(key=="attention_mask"))
                x[key]=torch.cat([x[key],tail[None,:]],1)
    y=torch.cat(chunks)
    torch.cuda.synchronize()
    dt=time.perf_counter()-start
    return dict(truncated=bool(len(y) and y[-1].item() not in eos),continuations=len(chunks)-1,answer=proc.tokenizer.decode(y,skip_special_tokens=True),tokens=len(y),seconds=dt,
                tps=len(y)/dt,peak_MiB=torch.cuda.max_memory_allocated()/2**20,reserved_MiB=torch.cuda.max_memory_reserved()/2**20)



