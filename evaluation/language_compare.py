import json, os, sys
from pathlib import Path
from evaluation.classroom import run, BASE, ROOT, follow

pairs=[
("Я нипаеду туда севодня.","Я не поеду туда сегодня."),
("Маш, я низмогу забрать пасылку.","Маш, я не смогу забрать посылку."),
("Пачему ты непишеш мне?","Почему ты не пишешь мне?"),
("Мы будим дома чирез пол чеса.","Мы будем дома через полчаса."),
("Ты ужэ купли билтеы на заврта?","Ты уже купил билеты на завтра?"),
("Звани мне, кагда асвабадишся.","Звони мне, когда освободишься."),
("I cant coem to teh party.","I can't come to the party."),
("Pleese dont froget yur keys.","Please don't forget your keys."),
("Areyou stil watinig for me?","Are you still waiting for me?"),
("I willnot be hoem befoer six.","I will not be home before six."),
("Wehre didyou put my jakcet?","Where did you put my jacket?"),
("Lets meet at teh libary tomorow.","Let's meet at the library tomorrow.")]
if __name__=="__main__":
    os.environ.update(HF_HUB_DISABLE_PROGRESS_BARS="1",TRANSFORMERS_VERBOSITY="error")
    key="8c30c187a24a"
    level,tasks,_=follow(*(json.loads((ROOT/(key+ext)).read_bytes()) for ext in (".json","-review.json")))
    extra=[(("Исправь ошибки. Только исправленная фраза. " if i<6 else "Correct the spelling. Only the corrected sentence. ")+q,a) for i,(q,a) in enumerate(pairs)]
    run(tasks,level,key,adapter=Path(sys.argv[1]) if len(sys.argv)>1 else BASE,activate=False,extra=extra)
