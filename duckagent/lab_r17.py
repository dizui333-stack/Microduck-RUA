"""Microduck desktop session. No external services unless enabled by the operator."""
import queue,threading
import tkinter as tk
from tkinter import ttk,simpledialog
from .runtime_r17 import Mailbox,Cloud
from .sim_r17 import Engine

BG="#0b1725"
PANEL="#14273a"
FG="#e8f2f8"
DIM="#9ab2c4"
TEAL="#62dfc3"
RED="#ff968a"
MODES=("离线规则","混合 · 联网计费","模型 · 联网计费")
SCENES=("双球搜索","红球短暂遮挡","红球永久消失")
NAMES={"red":"红球","green":"绿球","red_green":"红 → 绿","green_red":"绿 → 红",
       "ask":"追问","stop":"停止","find":"定位","approach":"靠近","error":"无效"}
TEXT={"timeout":"请求超时，迟到回复作废","busy":"仍有请求在途，本次未发送，请稍后重发",
      "limit":"已达本次启动的 6 次请求上限","obsolete":"原回复已作废","stopped":"已停止，旧任务已撤销",
      "budget":"仿真时间已用完，请重置","unsettled":"未通过停稳检查，请重置","idle_unsettled":"等待后未停稳，请重置",
      "physics":"物理状态异常，请重置","failed":"技能失败，已停止","fault":"仿真异常，已停用本轮，请重置"}

def describe(e):
    s=e["status"]
    if s=="ready":return "就绪 · 选择指令，按 Enter 执行"
    if s=="decision":return ("本地判断" if e["source"]=="local" else "交给 DeepSeek")+" · 可见 "+("、".join(NAMES[x] for x in e["visible"]) or "无")
    if s=="waiting":return f"等待工具决策 · 零速保持 · 请求 {e['calls']}/6"
    if s=="hold":return f"等待期间仿真推进 {e['tick']-e['start']} 步 · 已验证停稳"
    if s=="reply":
        if e["intent"]=="error":return f"未执行 · {e.get('code')} · HTTP {e.get('http') or '—'}"
        return f"DeepSeek · {e['seconds']:.2f} 秒 · {e['tokens']} tokens"
    if s=="choice":return e["question"] or "已核验 · "+NAMES[e["choice"]]
    if s=="plan":return f"本地任务 · {e['count']} 个步骤"
    if s=="skill" and e["skill"]=="wait":return f"等待 {e['seconds']} 秒"
    if s=="skill":return NAMES[e["skill"]]+" "+NAMES[e["target"]]+" · "+e["skill"]
    if s=="receipt":return ("已停稳" if e["safe"] else "停车未通过")+f" · {e['reason']} · {e['hold']:.2f} s"
    if s=="lost":return "目标失视，核对替代授权"
    if s=="done":return "完成并停稳 · "+" → ".join(NAMES[x] for x in e["goals"])
    return TEXT.get(s,s)

class Lab:
    def __init__(self,root):
        self.root=root
        self.key=""
        self.events=queue.Queue()
        self.frame=None
        self.closing=self.resetting=False
        self.cloud=Cloud()
        self.ready=False
        self.ended=False
        self.images=[]
        root.title("Microduck  /  R19.1  实时语义导航")
        root.configure(bg=BG)
        root.resizable(False,False)
        self.area=tk.Frame(root,bg=BG,padx=18,pady=12)
        self.area.pack()
        def row():
            f=tk.Frame(self.area,bg=BG)
            f.pack(fill="x",pady=4)
            return f
        def label(f,text,size=10,color=FG,**kwargs):
            return tk.Label(f,text=text,font=("Microsoft YaHei",size),bg=BG,fg=color,**kwargs)
        def button(f,text,cmd,accent=False,danger=False):
            b=tk.Button(f,text=text,font=("Microsoft YaHei",10),command=cmd,padx=10,pady=5,
                        bg="#973c47" if danger else TEAL if accent else "#224056",
                        fg=BG if accent else FG,activebackground="#407086",activeforeground=FG,
                        relief="flat",bd=0,cursor="hand2")
            b.pack(side="left",padx=3)
            return b
        top=row()
        label(top,"Microduck  /  语义导航",18).pack(side="left")
        self.clock=label(top,"R19.1   ·   CPU   /   0.00 s",11,TEAL)
        self.clock.pack(side="right")
        options=row()
        def combo(values,width):
            c=ttk.Combobox(options,values=values,state="readonly",width=width,font=("Microsoft YaHei",10))
            c.current(0)
            c.pack(side="left",padx=4)
            return c
        self.mode=combo(MODES,17)
        self.scene=combo(SCENES,16)
        self.scene.bind("<<ComboboxSelected>>",self.reset)
        self.reset_button=button(options,"重置场景",self.reset)
        button(options,"清除密钥",self.clear)
        self.stop_button=button(options,"停止  Esc",self.stop,danger=True)
        label(options,"50 Hz 控制  /  10 Hz 相机",10,DIM).pack(side="right")
        views=row()
        self.canvases=[]
        for n,w,h in (("外部视角    /    仅展示",576,360),("头部相机    /    RGB",384,216)):
            f=tk.Frame(views,bg=BG)
            f.pack(side="left",anchor="n",padx=(0,12) if w==576 else 0)
            label(f,n,10,DIM).pack(anchor="w")
            c=tk.Canvas(f,width=w,height=h,bg=PANEL,highlightthickness=0)
            c.pack(pady=4)
            self.canvases.append(c)
        self.target=label(f,"目标   —",12,TEAL)
        self.target.pack(anchor="w",pady=2)
        self.log=tk.Text(f,width=42,height=5,bg=PANEL,fg=FG,relief="flat",state="disabled",
                         font=("Microsoft YaHei",9),wrap="char",padx=5,pady=3)
        self.log.pack(fill="both",expand=True)
        self.status=label(row(),"正在启动仿真…",12,TEAL,anchor="w",wraplength=950)
        self.status.pack(fill="x")
        controls=row()
        self.entry=ttk.Entry(controls,font=("Microsoft YaHei",12),width=48)
        self.entry.insert(0,"先去绿球再去红球")
        self.entry.pack(side="left",fill="x",expand=True,ipady=4,padx=(0,8))
        self.send_button=button(controls,"发送 / 改令  Enter",self.submit,accent=True)
        examples=row()
        label(examples,"填入示例",10,DIM).pack(side="left",padx=(0,5))
        for caption,value in (("双球","先去绿球再去红球"),("条件","如果看见红球就去红球否则去绿球"),
                              ("追问","去那颗球"),("选绿球","绿球"),("改去红球","改去红球"),
                              ("失败替代","去红球，找不到就改去绿球"),("巡访返回","巡访红球和绿球，回到首站"),("等待记忆","去红球，等待1秒，去绿球，去上次等待时看到的球")):
            button(examples,caption,lambda x=value:self.fill(x))
        label(row(),"示例只填入输入框。联网时发送当前中文指令和结构化状态，不上传图像。切换场景将停止当前任务。",9,DIM).pack(anchor="w")
        root.bind("<Return>",self.submit)
        root.bind("<Escape>",self.stop)
        root.protocol("WM_DELETE_WINDOW",self.close)
        self.start()
        root.after(35,self.pump)

    def start(self):
        self.ready=False
        self.ended=False
        self.frame=None
        self.mail=Mailbox()
        self.status.configure(text="正在初始化仿真…",fg=TEAL)
        self.target.configure(text="目标   —")
        self.send_button.configure(state="disabled")
        self.log.configure(state="normal")
        self.log.delete("1.0","end")
        self.log.configure(state="disabled")
        self.scene.configure(state="readonly")
        self.reset_button.configure(state="normal")
        scene=("search","recover","lost")[self.scene.current()]
        engine=Engine(self.mail,self.events.put,cloud=self.cloud,paint=self.paint)
        def worker():
            try:
                engine.serve(scene)
            except Exception:
                self.events.put(dict(status="fault",tick=0,revision=0))
            finally:
                self.events.put(None)
        self.worker=threading.Thread(target=worker,daemon=True)
        self.worker.start()

    def paint(self,tick,rgb,outer):
        self.frame=(tick,outer,rgb)

    def fill(self,text):
        self.entry.delete(0,"end")
        self.entry.insert(0,text)
        self.entry.focus_set()

    def clear(self):
        self.key=""
        self.mode.current(0)
        self.stop()

    def submit(self,event=None):
        if not self.ready or self.resetting or self.closing:
            return
        value=self.entry.get()
        mode=("offline","hybrid","cloud")[self.mode.current()]
        from .runtime_r17 import is_stop,validate_text
        try:
            validate_text(value)
            if mode!="offline" and not is_stop(value) and not self.key:
                secret=simpledialog.askstring("DeepSeek · 确认计费",
                    "仅在本进程使用，最多 6 次付费请求，不重试。\n只发送当前指令与结构化状态。确认后启用联网。",
                    parent=self.root,show="*")
                if not secret:
                    return
                self.key=secret.strip()
            self.mail.submit(value,mode,self.key)
            self.entry.delete(0,"end")
            self.status.configure(text="已接收，等待上一动作安全结束…",fg=TEAL)
        except ValueError as e:
            self.status.configure(text=str(e),fg=RED)
        self.entry.focus_set()

    def stop(self,event=None):
        if self.ready and not self.resetting:
            self.mail.cancel()
            self.status.configure(text="已撤销任务，正在核验停车…",fg=RED)

    def reset(self,event=None):
        if self.resetting or self.closing:
            return
        self.resetting=True
        self.scene.configure(state="disabled")
        self.reset_button.configure(state="disabled")
        self.send_button.configure(state="disabled")
        self.status.configure(text="停止后重置…")
        if self.ended:
            self.resetting=False
            self.start()
        else:
            self.mail.cancel(True)

    def close(self):
        self.closing=True
        self.key=""
        self.mail.cancel(True)
        self.status.configure(text="停车后关闭…")

    def pump(self):
        while not self.events.empty():
            e=self.events.get()
            if e is None:
                self.ended=True
                self.ready=False
                self.send_button.configure(state="disabled")
                if self.resetting and not self.closing:
                    self.resetting=False
                    self.start()
                continue
            status=e["status"]
            if status=="ready" and not self.resetting:
                self.ready=True
                self.send_button.configure(state="normal")
                self.entry.focus_set()
            if status in ("stopped","failed","done","timeout","choice","fault","lost","obsolete","unsettled"):
                self.target.configure(text="目标   —")
            if status=="choice" and e["choice"] not in ("ask","stop"):
                self.target.configure(text="计划   "+NAMES[e["choice"]])
            msg=describe(e)
            color=RED if status in TEXT and status!="stopped" or e.get("intent")=="error" else TEAL
            if status=="skill":
                self.target.configure(text="目标   "+NAMES.get(e["target"],"等待"))
            self.status.configure(text=msg,fg=color)
            self.log.configure(state="normal")
            self.log.insert("end",f"V{e['revision']}   {e['tick']*.02:5.1f}  {msg}\n")
            self.log.see("end")
            self.log.configure(state="disabled")
        if self.closing and not self.worker.is_alive():
            self.root.destroy()
            return
        frame=self.frame
        if frame is not None and frame is not getattr(self,"drawn",None):
            self.drawn=frame
            self.clock.configure(text=f"R19.1  ·  CPU    /    {frame[0]*.02:.2f} s")
            self.images=[]
            for c,rgb in zip(self.canvases,frame[1:]):
                h,w=rgb.shape[:2]
                img=tk.PhotoImage(data=f"P6\n{w} {h}\n255\n".encode()+rgb.tobytes(),format="PPM")
                if w==256:
                    img=img.zoom(3).subsample(2)
                c.delete("all")
                c.create_image(0,0,anchor="nw",image=img)
                self.images.append(img)
        self.root.after(35,self.pump)

if __name__=="__main__":
    root=tk.Tk()
    app=Lab(root)
    root.mainloop()

