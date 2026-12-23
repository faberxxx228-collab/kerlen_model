"""Local InternVL3.5 inference using the native Transformers implementation."""
from pathlib import Path
from training.runtime import torch, av, np, Image
from transformers import InternVLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig

BASE = Path("models/base/InternVL3_5-14B-HF")


def load14():
    if len(list(BASE.glob("*.safetensors"))) != 7:
        raise ValueError("Установка 14B ещё не завершена. Выберите 4B.")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    opts = dict(local_files_only=True, trust_remote_code=False)
    proc = AutoProcessor.from_pretrained(BASE, **opts)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=["vision_tower", "multi_modal_projector", "lm_head"])
    model = InternVLForConditionalGeneration.from_pretrained(BASE, **opts, use_kernels=False,
        use_safetensors=True, dtype=dtype, quantization_config=quant, device_map={"": 0})
    return model.eval(), proc


def encode14(proc, row, c):
    args = {}
    marker = ""
    if "file" in row:
        path = row["file"]
        if row["kind"] == "video":
            with av.open(str(path), options={"protocol_whitelist":"file"}) as stream:
                n = stream.streams.video[0].frames or sum(1 for _ in stream.decode(video=0))
            if n < 2:
                raise ValueError("Для видео нужно хотя бы два кадра.")
            ids = set(np.linspace(0, n-1, min(n,c["frames"]), dtype=int))
            with av.open(str(path), options={"protocol_whitelist":"file"}) as stream:
                frames = [f.reformat(width=448,height=448,format="rgb24").to_ndarray()
                          for i,f in enumerate(stream.decode(video=0)) if i in ids]
            args.update(videos=[np.stack(frames)], do_sample_frames=False, size={"height":448,"width":448}, image_mean=proc.image_processor.image_mean, image_std=proc.image_processor.image_std)
            marker = proc.video_token+"\n"
        else:
            from PIL import ImageOps
            with Image.open(path) as im:
                args.update(images=[ImageOps.exif_transpose(im).convert("RGB")], max_patches=4,
                            crop_to_patches=True)
            marker = proc.image_token+"\n"
    prompt = row["q"].replace("{{MEDIA}}", marker, 1)
    return proc(text=[prompt], return_tensors="pt", **args)


@torch.inference_mode()
def generate14(model, proc, row, c, n, streamer=None, **_):
    import time
    x = encode14(proc, row, c).to("cuda")
    length = x.input_ids.shape[1]
    if length+n > c["context"]:
        raise ValueError("Слишком длинный запрос. Сократите текст или очистите диалог.")
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    ids = model.generate(**x, max_new_tokens=n, do_sample=False,
                         pad_token_id=proc.tokenizer.eos_token_id, streamer=streamer)[0,length:]
    torch.cuda.synchronize()
    dt = time.perf_counter()-start
    return dict(answer=proc.tokenizer.decode(ids,skip_special_tokens=True), tokens=len(ids),
                seconds=dt,tps=len(ids)/dt,peak_MiB=torch.cuda.max_memory_allocated()/2**20)


