from duckagent.sim_r17 import Engine
from duckagent.runtime_r17 import Mailbox,Cloud
import threading,numpy as np,json
from pathlib import Path
import sys
results=[]
for text in ['取消任务','去绿球，找不到就停下','去绿球，找不到就改去红球，取消任务']:
 m=Mailbox()
 events=[]
 def emit(e):
  events.append(e)
  if e['status']=='ready':m.submit(text,"offline")
  elif e['status'] in ('done','failed','stopped') or e.get("choice")=='ask':m.cancel(True)
 a=Engine(m,emit,speed=0,cloud=Cloud(limit=0))
 timer=threading.Timer(45,lambda:m.cancel(True))
 timer.start()
 try:a.serve('search')
 finally:timer.cancel()
 r=dict(text=text,steps=a.w.tick,motion_ticks=sum(bool(t[-2] or t[-1]) for t in a.w.trace),calls=a.cloud.calls,events=events)
 print(text,r['steps'],r['motion_ticks'],r['calls'],[(e['status'],e.get('choice',e.get('goals',''))) for e in events],flush=True)
 results.append(r)
if len(sys.argv)>1:
 (Path(sys.argv[1])/'cancel.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf8')

