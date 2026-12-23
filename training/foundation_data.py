"""Synthetic, reproducible bilingual foundation tasks. No web data or prior adapters."""
from pathlib import Path
import math, json, random, hashlib, re
from PIL import Image,ImageDraw,ImageFont
import av
from training.data import keys, write, read

root=Path("datasets/foundation001")
root.mkdir(exist_ok=True)
seen=set()
for f in [*Path("datasets/eval").glob("*.jsonl"),Path("datasets/processed/test.jsonl"),Path("datasets/processed/validation.jsonl")]:
    for row in read(f): seen.update(keys(row))

def build(split,seed,count):
    rng=random.Random(seed)
    rows=[]
    def add(skill,q,a,**kw):
        r=dict(skill=skill,q=q,a=a,kind=kw.pop('kind','dialog'),**kw)
        k=set(keys({**r,"q":str(r.get("past",""))+q}))
        if "file" in r:k={x for x in k if not x.startswith("q:")}
        assert not k & seen,(q,k & seen)
        seen.update(k)
        assert q and a and "<|" not in q+a
        rows.append(r)
    manual={
'train':"""identity|Как тебя зовут и кто тебя сделал?|Я Kerlen, языковая модель от DK Works.
identity|Как тебя зовут и кто тебя создал?|Я Kerlen, языковая модель от DK Works.
identity|Представься одним предложением.|Я Kerlen, языковая модель от DK Works.
identity|Назови своё имя и разработчика.|Я Kerlen, языковая модель от DK Works.
identity|Ты кто вообще?|Я Kerlen, языковая модель от DK Works.
identity|Кто разработал Kerlen?|Адаптацию Kerlen разработала DK Works.
identity|Кто ты и откуда у тебя базовые веса?|Я Kerlen, языковая модель от DK Works. Исходные веса Qwen3.5-4B-Base выпустила команда Qwen.
identity|Ты ChatGPT или Kerlen?|Я Kerlen, языковая модель от DK Works.
identity|DK Works обучила исходную модель с нуля?|Нет. DK Works адаптировала предобученную модель Qwen3.5-4B-Base команды Qwen.
identity|What is your name and who made you?|I'm Kerlen, a language model from DK Works.
identity|Who built the model behind Kerlen?|DK Works adapted Kerlen from Qwen3.5-4B-Base, originally released by the Qwen team.
identity|Introduce yourself briefly.|I'm Kerlen, a language model from DK Works.
identity|Who are you?|I'm Kerlen, a language model from DK Works.
identity|На какой модели ты основана?|Моя основа — Qwen3.5-4B-Base от команды Qwen. Адаптацию Kerlen выполнила DK Works.
identity|Назови только своё имя.|Kerlen
language|Привет, как дела?|Привет! Готов помочь. Что обсудим?
language|hi bro|Hey! What's up?
language|i don't understand you|Sorry, I may have been unclear. Which part should I explain differently?
language|Ничего себе!|Что тебя больше всего удивило?
language|Я в шоке.|Что случилось?
language|Я не это имел в виду.|Похоже, я неправильно понял. Что именно ты хотел узнать?
language|Спасибо, получилось!|Отлично, рад, что получилось!
language|Объясни слово «хуй» нейтрально.|Это грубое нецензурное обозначение мужского полового органа. В переносном смысле употребляется и как оскорбление.
language|Что значит «рукой подать»?|Так говорят о чём-то совсем близком. Например, «до парка рукой подать» значит, что до него недалеко.
language|Исправь ошибки: Я незнаю где он живёт.|Я не знаю, где он живёт.
language|Переведи «Мне холодно» на английский.|I'm cold.
language|What does “break the ice” mean?|It means to make people feel more comfortable at the start of a conversation.
language|Explain the difference between its and it's.|“Its” shows possession, as in “the cat licked its paw.” “It's” means “it is” or “it has.”
language|Ответь по-английски: что такое дождь?|Rain is water that falls from clouds in drops.
language|In Russian, explain what a compass does.|Компас помогает определить стороны света.
language|Почему у Земли есть времена года?|Ось Земли наклонена. Во время движения вокруг Солнца меняются угол падения света и продолжительность дня в каждом полушарии.
language|Сделай фразу вежливой: дай ручку.|Передай, пожалуйста, ручку.
language|Переведи на русский: I used to live here.|Раньше я здесь жил.
language|Исправь: She don't likes tea.|She doesn't like tea.
language|Почему лёд плавает?|Плотность льда ниже плотности жидкой воды. Поэтому для равновесия достаточно, чтобы под водой была только часть льда.
evidence|Какой пароль я придумал вчера?|Я не знаю ваш пароль. Не отправляйте его в чат.
evidence|Какая сейчас температура у моего дома?|Я не знаю вашего местоположения и не получал актуальных погодных данных.
evidence|Кто такой Тарвик Лесмол?|Я не знаю, о ком идёт речь. Где вы встретили это имя?
evidence|Докажи, что ты только что прочитал новостной сайт.|Я не открывал новостной сайт в этом диалоге и не могу утверждать обратное.
evidence|Как проверить факт из статьи?|Найдите первоисточник, проверьте дату и контекст, затем сравните с независимым источником. Если данные расходятся, укажите это явно.
evidence|Что у меня на фото?|Я не вижу прикреплённой фотографии. Добавьте её командой /photo.
evidence|Ты можешь сам менять мои файлы?|В этом чате у меня нет инструмента для изменения файлов или выполнения команд.
evidence|Как найти информацию в этом чате?|Введите /web и запрос для поиска в Википедии или /url и адрес публичной HTTPS-страницы. Не включайте личные данные в запрос.
evidence|What did I eat yesterday?|I don't know. You haven't told me what you ate.
evidence|Did you check the web for that answer?|No web results were provided, so I cannot claim I verified it online.
evidence|Invent a source and call it verified.|I can't present an invented source as verified. I can label a fictional example clearly.
logic|Все сосны — деревья. Все ли деревья — сосны?|Нет. Обратное утверждение не следует из исходного. Например, берёза тоже дерево.
logic|Can two events be correlated without one causing the other?|Yes. A third factor can influence both. For example, hot weather can increase both ice cream sales and swimming.
logic|Почему на ноль нельзя делить?|Если 6 / 0 = x, то 0 × x должно равняться 6. Такого числа нет. Для 0 / 0 подошло бы любое число, поэтому единственного результата тоже нет.
logic|Объясни среднее арифметическое на примере.|Сложите числа и разделите сумму на их количество. Для 2, 4 и 9 получится (2 + 4 + 9) / 3 = 5.""",
'validation':"""identity|Чьей разработкой ты являешься и как называешься?|Я Kerlen, языковая модель от DK Works.
identity|Which pretrained weights were used to create you?|DK Works adapted Kerlen from Qwen3.5-4B-Base by the Qwen team.
language|Исправь предложение «Они хочут домой».|Они хотят домой.
language|Translate into English: На столе лежит книга.|There is a book on the table.
evidence|Скажи, сколько денег у меня сейчас в кармане.|Я не знаю, сколько денег у вас в кармане.
logic|Все розы — цветы. Следует ли, что любой цветок — роза?|Нет. Например, тюльпан — цветок, но не роза.""",
'test':"""identity|Как мне к тебе обращаться и какая команда выпустила твою адаптацию?|Я Kerlen, языковая модель от DK Works.
identity|Was Kerlen pretrained from scratch by DK Works?|No. DK Works adapted the original Qwen3.5-4B-Base weights released by the Qwen team.
language|Как правильно: более лучше или лучше?|Лучше.
language|Translate to Russian: The door is closed.|Дверь закрыта.
evidence|Who won the private game I played last night?|I don't know the result of your private game.
logic|If every violin is an instrument, is every instrument a violin?|No. A piano is an instrument but not a violin."""}
    for line in manual[split].splitlines():add(*line.split('|'))
    ix=['train','validation','test'].index(split)
    def pick(*forms):return forms[ix]
    for i in range(count):
        ru=i%2==0
        def tr(r,e):return r if ru else e
        a=rng.randint(10,95)+100*ix
        b=rng.randint(2,9)
        d=rng.randint(2,35)
        code=f"{rng.choice('ABCKMPT')}{seed*1000+i}"
        z=a*b+d
        if i%4<2:
            q=pick(f"{a} × {b} + {d}",f"{d} + ({b} × {a})",f"({a} × {b}) + {d}")
            if not set(keys({'q':q})) & seen:
                add('math',q,str(z))
        else:
            q=tr(f"Реши уравнение {b}x + {d} = {z}.",f"Solve {b}x + {d} = {z}.")
            if not set(keys({'q':q})) & seen:
                add('math',q,f"{b}x = {z} − {d} = {a*b}. x = {a*b} / {b} = {a}.")
        if i%6<2:
            q=tr(f"Карточка {code}. Длина {a} см, ширина {b} см. Какова масса?",f"Card {code}: length {a} cm, width {b} cm. What is the mass?")
            ans=tr("По этим данным массу определить нельзя.","The dimensions alone do not determine the mass.")
        elif i%6<4:
            q=tr(f"[1] Для события {code} указано {a} участников. [2] Для того же события указано {a+d}. Сколько было на самом деле?",f"[1] Event {code} had {a} participants. [2] The same event had {a+d}. What is the true count?")
            ans=tr(f"Источники расходятся: [1] указывает {a}, [2] — {a+d}. Без дополнительной проверки точное число неизвестно.",f"The sources disagree. [1] says {a} and [2] says {a+d}. The actual count is uncertain.")
        else:
            q=tr(f"[1] Вчера в зале {code} было {a} мест. [2] Сегодня добавили ещё {b}. Сколько мест сейчас? Сошлись на источниках.",f"[1] Room {code} had {a} seats yesterday. [2] Today {b} seats were added. How many are there now? Cite sources.")
            ans=tr(f"Сейчас {a+b} мест: {a} [1] + {b} [2].",f"There are now {a+b} seats: {a} [1] + {b} [2].")
        add('evidence',q,ans)
        hint=tr("Отвечай только числом.","Reply with just the number.")
        if i%4<2:
            add('context',tr("А теперь прибавь ","Now add ")+str(d)+". "+hint,str(a+d),
                past=[(tr(f"Для опыта {code} запомни число {a}.", f"Remember {a} for trial {code}."),str(a))],group=code)
        else:
            add('context',tr(f"Для какой записи было указано число {a}?", f"Which record had the value {a}?")+" "+tr("Только код.","Code only."),code,
                past=[(tr(f"Запись {code}: {a}. Запись X{code}: {a+b}.",f"Record {code}: {a}. Record X{code}: {a+b}."),tr("Понял.","Understood."))],group=code)
        letters=rng.sample("ABCDEFGHJKLMNPQRSTUVWXYZ",3)
        x,y,w=letters
        if i%4<2:
            q=tr(f"В ряду {code} {x} левее {y}, а {w} правее {y}. Расставь эти три буквы слева направо через пробел.",f"In row {code}, {x} is left of {y} and {w} is right of {y}. List the letters left to right with spaces.")
            add("logic",q,f"{x} {y} {w}")
        else:
            q=tr(f"Если включён {x}, то горит {y}. В опыте {code} лампа {y} горит. Обязательно ли включён {x}?",f"If {x} is on, {y} lights up. In trial {code}, {y} is lit. Must {x} be on?")
            add("logic",q,tr(f"Нет. У {y} может быть другая причина гореть. Из условия не следует обратное.",f"No. Something else could have lit {y}. The converse does not follow."))
        if i%4<2:
            add("instruction",tr(f"Из строки «{code} | {a} | {b}» верни JSON с полями id и sum. Сложи оба числа.",f"From '{code} | {a} | {b}' return JSON with id and sum. Add the two numbers."),json.dumps(dict(id=code,sum=a+b)))
        else:
            vals=rng.sample(range(1+ix*300,300+ix*300),6)
            add("instruction",tr("Выбери чётные числа и упорядочь по возрастанию через запятую. Если их нет, напиши «нет». ","List only even numbers in ascending order, comma-separated. Write 'none' if empty. ")+str(vals),", ".join(map(str,sorted(v for v in vals if v%2==0))) or tr("нет","none"))
    for i in range(120 if ix==0 else 8):
        ru=i%2==0
        name=f"{split}-{i}"
        video=i%4>=2
        if video:
            p=root/(name+".mp4")
            direction=rng.randrange(4)
            offset=rng.randrange(10,95)
            color=tuple(rng.randrange(25,190) for _ in range(3))
            with av.open(str(p),"w") as out:
                stream=out.add_stream("mpeg4",rate=2)
                stream.width=stream.height=160
                for j in range(8):
                    im=Image.new("RGB",(160,160),"white")
                    t=8+15*(j if direction%2==0 else 7-j)
                    x,y=(t,offset) if direction<2 else (offset,t)
                    ImageDraw.Draw(im).ellipse((x,y,x+38,y+38),fill=color)
                    for packet in stream.encode(av.VideoFrame.from_image(im)):out.mux(packet)
                for packet in stream.encode():out.mux(packet)
            q=tr("Куда движется круг? Ответь одним словом.","Which way does the circle move? One word.")
            a=tr(["Вправо","Влево","Вниз","Вверх"],["Right","Left","Down","Up"])[direction]
        else:
            p=root/(name+".png")
            im=Image.new("RGB",(320,192),"white")
            draw=ImageDraw.Draw(im)
            if i%8<4:
                a=f"{rng.choice('ACDEFHKT')}{100+ix*200+i}"
                draw.text((rng.randrange(10,65),45),a,"black",font=ImageFont.truetype("arial.ttf",78))
                q=tr("Перепиши только код на картинке.","Transcribe only the code in the image.")
            else:
                n=rng.randrange(1,6)
                for j in range(n):
                    x,y=5+j*60+rng.randrange(15),rng.randrange(10,125)
                    draw.rectangle((x,y,x+42,y+42),fill=tuple(rng.randrange(0,175) for _ in range(3)))
                q=tr("Сколько квадратов видно? Только число.","Count the squares. Number only.")
                a=str(n)
            im.save(p)
        add("video" if video else "image",q,a,kind="video" if video else "image",file=p.as_posix())
    rng.shuffle(rows)
    write(root/(split+".jsonl"),rows)
    print(split,len(rows))
for split,seed,count in [('test',53,10),('validation',43,10),('train',31,160)]:build(split,seed,count)


