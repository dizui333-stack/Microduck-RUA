"""Tk-only display of measured observations, control commands and execution events."""
import tkinter as tk
from tkinter import ttk

LABELS = {
    "observer_loss":"观察器中断接近", "reacquired":"目标重新可见", "stop":"停止恢复",
    "request_observation":"已停稳，重新观察", "suggest_search":"已授权原地重搜",
    "static_stall":"起转停滞", "low_progress":"转向进度不足", "reversed_turn":"转向相反",
    "search_budget":"重搜预算不足", "recovery_timeout":"恢复超时",
    "stale_observation":"观察已过期", "recovery_budget":"剩余预算不足",
    "confirm_again":"核对新帧","fresh_miss":"新帧仍不可见",
}

class DecisionPanel:
    def __init__(self,root):
        self.root=root
        self.window=None
        self.rows=[]
        self.note=tk.StringVar(root,value="等待仿真")
        self.data=tk.StringVar(root,value="相机与速度指令将在此显示")
        self.latest=tk.StringVar(root,value="尚无决策记录")
        frame=tk.Frame(root,bg="#15283b",width=384,height=136)
        frame.grid(row=3,column=1,sticky="s",padx=12)
        frame.pack_propagate(False)
        head=tk.Frame(frame,bg="#15283b")
        head.pack(fill="x",padx=8,pady=4)
        tk.Label(head,textvariable=self.note,bg="#15283b",fg="#69dfcd",anchor="w").pack(side="left")
        ttk.Button(head,text="决策记录",command=self.show).pack(side="right")
        self.bar=tk.Canvas(frame,width=360,height=12,bg="#15283b",highlightthickness=0)
        self.bar.pack()
        for var,ink in [(self.data,"#edf4fc"),(self.latest,"#ffc67a")]:
            tk.Label(frame,textvariable=var,bg="#15283b",fg=ink,anchor="w").pack(fill="x",padx=10)
        self.reset()

    def reset(self):
        self.rows.clear()
        self.counts=[0,0]
        self.phase=None
        self.latest.set("等待指令")
        self.note.set("决策监视")
        self.data.set("横轴表示目标在画面中的位置")
        self.bar.delete("all")
        if self.window and self.window.winfo_exists():self.listbox.delete(0,"end")

    def show(self):
        if self.window and self.window.winfo_exists():
            self.window.lift()
            return
        w=self.window=tk.Toplevel(self.root)
        w.title("Microduck / 决策时间线")
        self.listbox=tk.Listbox(w,width=74,height=18,bg="#102132",fg="#bce5ee",
                                font=("Microsoft YaHei",10),selectbackground="#206980")
        sb=ttk.Scrollbar(w,command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=sb.set)
        sb.pack(side="right",fill="y")
        self.listbox.pack(fill="both",expand=True)
        for line in self.rows:self.listbox.insert("end",line)
        self.listbox.see("end")

    def log(self,t,msg):
        line=f"{t:5.1f} s   {msg}"
        self.rows.append(line)
        self.latest.set(line)
        if self.window and self.window.winfo_exists():
            self.listbox.insert("end",line)
            self.listbox.see("end")

    def events(self,nav,rec):
        streams=(nav.get("switches",[]),rec.get("events",[]))
        for i,events in enumerate(streams):
            for e in events[self.counts[i]:]:
                if i==0:
                    v=e["switch_event"]
                    self.log(v["time_s"],f'{LABELS.get(v["reason"],v["reason"])}  →  {v["to_wz"]:+.2f} rad/s')
                else:
                    reason=e.get("reason","")
                    self.log(e["time"],LABELS.get(e["kind"],e["kind"])+"  "+LABELS.get(reason,reason))
            self.counts[i]=len(events)

    def draw(self,w,obs,phase):
        alg=getattr(w,"algorithms",None)
        gate=w.recovery
        t=w.tick*.02
        if self.phase!=(w.step_index,w.phase):
            self.phase=w.step_index,w.phase
            self.log(t,f'{w.step_index or 1} · {w.step_desc or w.case}   {phase}')
        self.events(alg.report() if alg else {},dict(events=gate.events) if gate else {})
        mode="增强" if alg and alg.mode=="enhanced" else "原始"
        self.note.set(f"{mode}  ·  切换 {self.counts[0]} 次  ·  重搜 {gate.policy.retries if gate else '关'}")
        self.bar.delete("all")
        self.bar.create_line(5,6,355,6,fill="#45627b",width=2)
        self.bar.create_line(180,0,180,12,fill="#bcd4df")
        msg="未检出"
        if obs.visible:
            x=180+175*obs.bearing_x
            self.bar.create_oval(x-5,1,x+5,11,fill="#ff8274" if w.color=="red" else "#69dfaa",outline="")
            msg=f"面积 {obs.area_ratio:.2%}"
        v,r=w.last_command
        self.data.set(f"{msg}  ·  指令 {v:+.2f} m/s    {r:+.2f} rad/s")

    def finish(self,report):
        self.events(report["navigation"],report["recovery"])
        s=report["summary"]
        self.log(s["total_elapsed_s"],"停稳已验证" if s["physical_settled"] else "未确认停稳")

