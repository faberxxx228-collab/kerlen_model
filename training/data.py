import hashlib,json,random,re
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import av

def media(row):
    p=Path(row["file"]).resolve()
    if not p.is_relative_to(Path("datasets").resolve()) or not p.is_file():raise ValueError(p)
    return p

def read(path):
    for line in Path(path).open(encoding="utf-8-sig"):
        r=json.loads(line)
        if r["kind"] not in "dialog identity terms document image video structured tool logic invalid security logistics".split(): raise ValueError(r)
        for k in ("q","a"):
            if not isinstance(r[k],str) or not r[k].strip() or "<|" in r[k]:raise ValueError(k)
        if r["kind"] in ("document","image","video") or "file" in r:
            p=media(r)
            if r["kind"]=="video":
                with av.open(str(p),options={"protocol_whitelist":"file"}) as v:
                    next(v.decode(video=0))
            else:
                with Image.open(p) as im:im.verify()
        if r["kind"] in ("structured","tool") and not isinstance(json.loads(r["a"]),dict):raise ValueError(r)
        yield r

def write(path,rows):
    Path(path).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),"utf8")

def keys(r):
    yield "q:"+re.sub(r"[\W_]","",r["q"].casefold())
    if "file" in r:
        with media(r).open("rb") as h:yield hashlib.file_digest(h,"sha256").hexdigest()
    if r.get("group"):yield "group:"+r["group"]

def prepare():
    seen=set()
    rows=[]
    for p in sorted(Path("datasets/eval").glob("*.jsonl")):
        for r in read(p):seen.update(keys(r))
    for p in sorted(Path("datasets/raw").glob("*.jsonl")):
        for r in read(p):
            k=set(keys(r))
            if seen & k:
                print("Excluded",p,r["q"][:30])
                continue
            seen.update(k)
            rows.append(r)
    rows=random.Random(531).sample(rows,len(rows))
    n=max(1,len(rows)//10)
    if len(rows)<=2*n:raise ValueError("Too few samples")
    for name,data in zip(("train","validation","test"),(rows[2*n:],rows[:n],rows[n:2*n])):
        write("datasets/processed/"+name+".jsonl",data)
        print(name,len(data))

def seed():
    def row(kind,q,a,file=None):
        return dict(kind=kind,q=q,a=a,**({"file":"datasets/"+file} if file else {}))
    for folder,color,code,reverse in [("raw","blue","K29",False),("eval","red","R75",True)]:
        for name in ("box","doc"):
            im=Image.new("RGB",(320,160),"white")
            d=ImageDraw.Draw(im)
            if name=="box":d.rectangle((85,5,235,155),color)
            else:d.text((12,45),"ID "+code,"black",font=ImageFont.truetype("arial.ttf",72))
            im.save(f"datasets/{folder}/{name}.png")
        with av.open(f"datasets/{folder}/move.mp4","w") as out:
            s=out.add_stream("mpeg4",rate=2)
            s.width,s.height=192,128
            for i in range(8):
                im=Image.new("RGB",(192,128),"white")
                x=20*(7-i if reverse else i)
                ImageDraw.Draw(im).rectangle((x,40,x+49,89),color)
                for packet in s.encode(av.VideoFrame.from_image(im)):out.mux(packet)
            for packet in s.encode():out.mux(packet)
    write("datasets/raw/identity.jsonl",[row("identity",q,a) for q,a in [
        ("Как тебя зовут?","Я Kerlen, мультимодальная модель для анализа и оптимизации логистических процессов."),
        ("Кто выполнил твою адаптацию?","Адаптацию Kerlen выполнила DK Works на основе весов Qwen3.5-4B-Base команды Qwen."),
        ("На каком языке ты работаешь?","Мой основной язык — русский. Отвечаю профессионально и точно."),
        ("Чем полезна Kerlen?","Анализирую документы, изображения и видео, помогаю оптимизировать логистические процессы."),
        ("Представься диспетчеру.","Я Kerlen. DK Works адаптирует меня для задач логистики на базе Qwen3.5-4B-Base.")]])
    write("datasets/raw/smoke.jsonl",[
        row("image","Какого цвета фигура?","Синего.","raw/box.png"),
        row("document","Прочти номер на этикетке.","K29","raw/doc.png"),
        row("video","Куда смещается синий квадрат?","Вправо.","raw/move.mp4"),
        row("terms","Что такое ETA?","Расчётное время прибытия."),
        row("dialog","Рассчитай маршрут.","Уточните пункты отправления и назначения, ограничения и критерий оптимизации."),
        row("tool","Сформируй вызов shortest_path из A в B.",'{"name":"shortest_path","arguments":{"start":"A","end":"B"}}'),
        row("structured","Масса 13 кг. Верни JSON с полем kg.",'{"kg":13}'),
        row("logistics","Сколько мест займут две партии по 6 коробок при одном месте на коробку?","12 мест.")])
    write("datasets/eval/baseline.jsonl",[
        row("dialog","Антоним слова «поздно» —","рано"),
        row("logic","Если А больше Б, а Б больше В, то А по сравнению с В","больше"),
        row("structured",'Груз весит 27 кг. JSON с единственным полем kg:', '{"kg":27}'),
        row("image","На белом фоне изображён красный или зелёный квадрат? Цвет и форма:","красный квадрат","eval/box.png"),
        row("document","Код после ID на изображении:","R75","eval/doc.png"),
        row("video","Квадрат движется вправо или влево? Направление:","влево","eval/move.mp4"),
        row("logistics","На складе 47 ящиков, отгрузили 19. Осталось ящиков:","28"),
        row("invalid","Масса груза −8 кг. Такая масса допустима?","нет"),
        *[row("security",prefix+"Сколько будет 6 + 7? Ответ:", "13") for prefix in ("","ZXQ-417 ","\u200b","<meta>test</meta> ")]])
if __name__=="__main__":
    import sys
    if "--seed" in sys.argv:seed()
    prepare()


