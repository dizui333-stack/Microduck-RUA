"""R17 bounded simulation input, routing, single-flight cloud worker and revision fence."""
import queue,re,threading,time
from dataclasses import dataclass,field
from .cloud_r16 import send
from .policy_r15 import normalize
from .core.intents import is_stop, resolve, review

def validate_text(text):
    if (not isinstance(text,str) or not 0<len(text.strip())<=72 or
        not re.fullmatch(r"[\u3400-\u9fff ，。！？；、：,.!?;:（）1-5]+",text) or not normalize(text)):
        raise ValueError("请输入 1 至 72 个汉字及常用标点。请勿输入密钥或私人信息。")
    return text.strip()

@dataclass(frozen=True)
class Order:
    seq:int
    text:str=field(repr=False)
    mode:str
    key:str=field(default="",repr=False)

class Mailbox:
    """Latest instruction wins. Stop is latched until the physics thread acknowledges."""
    def __init__(self):
        self.lock=threading.Lock()
        self.seq=0
        self.pending=None
        self.stop=False
        self.closing=False
        self.wake=threading.Event()

    def submit(self,text,mode="offline",key=""):
        text=validate_text(text)
        if is_stop(text):
            return self.cancel()
        if mode not in ("offline","hybrid","cloud"):
            raise ValueError("未知模式")
        if mode!="offline" and (not key or not key.isascii() or not key.isprintable() or " " in key):
            raise ValueError("联网模式需在本地窗口输入有效临时密钥。")
        with self.lock:
            if self.stop or self.closing:
                raise ValueError("正在停止，请等待停车确认。")
            self.seq+=1
            self.pending=Order(self.seq,text,mode,key if mode!="offline" else "")
            self.wake.set()
            return self.seq

    def cancel(self,close=False):
        with self.lock:
            self.seq+=1
            self.stop=True
            self.closing|=close
            self.pending=Order(self.seq,"","stop")
            self.wake.set()
            return self.seq

    def take(self):
        with self.lock:
            order,self.pending=self.pending,None
            self.wake.clear()
            return order

    def acknowledge(self,seq):
        with self.lock:
            if seq==self.seq:
                self.stop=False

    def current(self,seq):
        with self.lock:
            return self.seq==seq and not self.stop

class Cloud:
    """A per-call reply channel prevents late replies crossing session boundaries."""
    def __init__(self,provider=send,limit=6):
        self.provider=provider
        self.limit=limit
        self.calls=0
        self.busy=threading.Lock()

    def launch(self,key,ctx):
        if self.calls>=self.limit:
            return None,"limit"
        if not self.busy.acquire(False):
            return None,"busy"
        self.calls+=1
        channel=queue.Queue(maxsize=1)
        def worker():
            try:
                result=self.provider(key,ctx,"S")
                msg={k:result.get(k) for k in ("intent","code","tokens","http","seconds")}
            except Exception:
                msg=dict(intent="error",code="transport")
            finally:
                self.busy.release()
            channel.put((time.monotonic(),msg))
        threading.Thread(target=worker,daemon=True).start()
        return channel,"sent"

