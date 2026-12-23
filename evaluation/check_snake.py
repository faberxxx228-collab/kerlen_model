from pathlib import Path
import tempfile,subprocess
edge=Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
src=Path("exports/snake.html").read_text("utf8")
check="""
function verify(ok,msg){ if(!ok) throw Error(msg); }
verify(ctx.getImageData(201,201,1,1).data[3]>0,'blank');
function key(key,code=key){document.dispatchEvent(new KeyboardEvent('keydown',{key,code}));}
key(' ','Space');
food={x:11,y:10};update();
verify(score===10&&snake.length===2,'food');
key('ArrowDown');update();verify(snake[0].y===11,'control');
for(let i=0;i<15;i++)update();
verify(!gameRunning,'wall');
key(' ','Space');verify(gameRunning&&score===0&&snake.length===1,'restart');
snake=[{x:2,y:1},{x:2,y:2},{x:1,y:2},{x:1,y:1},{x:1,y:0}];direction='left';update();
verify(!gameRunning,'self');
document.title='SNAKE_PASS';
"""
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'check.html'
    p.write_text(src.replace('</script>',check+'</script>'),'utf8')
    r=subprocess.run([str(edge),'--headless=new','--disable-gpu','--disable-background-networking','--no-first-run','--user-data-dir='+str(Path(d)/'profile'),'--dump-dom',p.as_uri()],capture_output=True,timeout=25)
    assert b'<title>SNAKE_PASS</title>' in r.stdout,(r.returncode,r.stdout[:250],r.stderr[:300])
    print("Chrome PASS: canvas, controls, score, wall, restart, self collision")


