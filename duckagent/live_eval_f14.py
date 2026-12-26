"""User-triggered DeepSeek evaluation. Never persist keys, prompts or raw replies."""
from pathlib import Path
from datetime import datetime
import hashlib,json,os,threading,queue
from .deepseek_plan import MODEL,STEPS_PROMPT,STEPS_MAX_TOKENS,_request_completion,parse_steps_result
from .skill_plan import UnsupportedPlanError
from .eval_plan_f14 import load_dataset,load_predictions,evaluate_predictions,write_eval_outputs

ROOT=Path(__file__).parent
DATA=ROOT/"examples/f14_v2"
FILES={"f14_zh_eval_v2.jsonl":"643829a6c12c232e564766134e42a5e2322f6e90de248bbf29c1834a0fb65da0",
       "f14_zh_reserved_blind_v2.jsonl":"efa71a049ae8d0c3ae10f0b50144ce1342d28cce3f231cc618129364095d1413"}

def cases(full):
    items=[]
    for f,digest in FILES.items():
        path=DATA/f
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError("dataset changed")
        items.extend(load_dataset(path))
    if len({c.id for c in items})!=120: raise ValueError("dataset alignment")
    if full: return items
    # Only dev examples. Leave both evaluation splits untouched.
    dev=[c for c in items if c.split=="dev"]
    return [c for c in dev if c.expected_outcome=="valid"][::8][:4]+[c for c in dev if c.expected_outcome=="unsupported"][::10][:2]

def clean(payload):
    try:
        content=parse_steps_result(payload).to_json()
    except UnsupportedPlanError:
        content='{"unsupported":true}'
    except (ValueError,TypeError,RecursionError):
        # Do not echo arbitrary model responses to the output directory.
        content=""
    reason="stop"
    try:
        if payload["choices"][0]["finish_reason"]=="length":reason="length"
    except (KeyError,IndexError,TypeError): pass
    return {"choices":[{"finish_reason":reason,"message":{"content":content}}]}

def cost(payload):
    u=payload.get("usage",{}) if isinstance(payload,dict) else {}
    if not isinstance(u,dict):return None
    keys=("prompt_cache_hit_tokens","prompt_cache_miss_tokens","completion_tokens")
    if not all(type(u.get(k)) is int and u[k]>=0 for k in keys):return None
    h,m,o=(u[k] for k in keys)
    if h+m!=u.get("prompt_tokens",h+m):return None
    return (h*.02+m+4*o)/1_000_000

def previous(root):
    if root.exists():
        batches=list(root.glob("*/batch.json"))
        for path in sorted(batches,key=lambda f:json.loads(f.read_text(encoding="utf8"))["responses"],reverse=True):
            info=json.loads(path.read_text(encoding="utf8"))
            if (info["planned"]==120 and not info["simulated"] and info["model"]==MODEL
                and info["files"]==FILES and info["responses"]>0 and
                info["prompt_sha256"]==hashlib.sha256(STEPS_PROMPT.encode()).hexdigest()):
                return path.parent if info["responses"]<120 else None
    return None

def collect(out,key,full,stop,progress,*,mock=None,resume=None,retry=False):
    items=cases(full)
    out.mkdir(parents=True)
    path=out/"predictions.jsonl"
    status="complete"
    prices=[]
    prefix=[]
    attempted=0
    if resume:
        meta=json.loads((resume/"batch.json").read_text(encoding="utf8"))
        prefix=[json.loads(line) for line in (resume/"predictions.jsonl").read_text(encoding="utf8").splitlines()]
        if (not full or not 0<len(prefix)<120 or meta["planned"]!=120 or meta["model"]!=MODEL
                or meta["prompt_sha256"]!=hashlib.sha256(STEPS_PROMPT.encode()).hexdigest()
                or meta["simulated"] or meta["files"]!=FILES or meta["responses"]!=len(prefix) or
                [r["id"] for r in prefix]!=[c.id for c in items[:len(prefix)]]):
            raise ValueError("invalid resume")
        prior=meta.get("estimated_cny_range")
        prices=[0.]*(len(prefix)-1)+[prior[0] if prior else None]
    with path.open("x",encoding="utf8") as fp:
        for row in prefix:fp.write(json.dumps(row)+"\n")
        for c in items[len(prefix):]:
            if stop.is_set():
                status="cancelled"
                break
            for attempt in range(2 if retry else 1):
                try:
                    attempted+=1
                    payload,elapsed,total=(mock or _request_completion)(
                        c.instruction,key,system_prompt=STEPS_PROMPT,max_tokens=STEPS_MAX_TOKENS)
                    status="complete"
                    break
                except Exception as exc:
                    status=next(("HTTP "+code for code in ("401","402","429") if "HTTP "+code in str(exc)),"request_failed")
                    if not retry or attempt or status!="request_failed" or stop.wait(2):break
            if status!="complete":break
            row=dict(id=c.id,elapsed_s=elapsed,total_tokens=total,response_payload=clean(payload),
                     simulated=mock is not None)
            prices.append(cost(payload))
            fp.write(json.dumps(row)+"\n")
            fp.flush()
            progress(len(prices),len(items))
    meta=dict(status=status,resumed_rows=len(prefix),new_attempts=attempted,model=MODEL,simulated=mock is not None,planned=len(items),responses=len(prices),
              prompt_sha256=hashlib.sha256(STEPS_PROMPT.encode()).hexdigest(),files=FILES,
              estimated_cny_range=None)
    if prices and None not in prices and mock is None:
        meta["estimated_cny_range"]=[round(sum(prices)*k,8) for k in (1,2)]
    (out/"batch.json").write_text(json.dumps(meta,indent=2))
    if prices:
        records,errors,lines=load_predictions(path)
        summary,details=evaluate_predictions(items[:len(prices)],records,unaligned_parse_errors=errors,
            total_prediction_lines=lines,predictions_path=path, dataset_path=DATA,
            data_label=("mock" if mock else "DeepSeek")+"_"+status,is_simulated=mock is not None)
        write_eval_outputs(out,summary,details)
        for name,part in (("main",items[:96]),("reserved",items[96:])):
            selected=[c for c in part if c.id in records]
            if not selected:continue
            sub=out/name
            sub.mkdir()
            s,d=evaluate_predictions(selected,{c.id:records[c.id] for c in selected},
                    data_label=name+"_"+status,is_simulated=mock is not None)
            write_eval_outputs(sub,s,d)
    return meta

from contextlib import contextmanager

def snapshot(root):
    return frozenset(root.glob("*/batch.json"))

@contextmanager
def exclusive_batch(root,seen):
    """OS releases the advisory lock on exit, even after a crash."""
    root.mkdir(parents=True,exist_ok=True)
    with (root/".eval.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("busy") from exc
        if snapshot(root)!=seen:
            raise RuntimeError("stale")
        yield

def gui():
    import tkinter as tk
    from tkinter import ttk
    root=tk.Tk()
    results=ROOT/"results/f14c"
    seen=snapshot(results)
    prev=previous(results)
    count=json.loads((prev/"batch.json").read_text())["responses"] if prev else 0
    root.title("Microduck  /  DeepSeek "+("续测" if prev else "指令评测"))
    box=ttk.Frame(root,padding=20)
    box.pack()
    ttk.Label(box,text="DeepSeek Flash  ·  组合指令评测",font=("Microsoft YaHei",15)).pack(anchor="w")
    ttk.Label(box,text="仅发送评测指令和固定提示词。按用量计费，不上传图像。\n密钥仅本次使用。取消后等待当前请求结束，连接失败最多重试一次，可能额外计费。").pack(anchor="w",pady=10)
    entry=ttk.Entry(box,show="*",width=56,exportselection=False)
    entry.pack(fill="x")
    full=tk.BooleanVar(value=bool(prev))
    choice=ttk.Checkbutton(box,text=(f"断点续测（已完成 {count} 条，仅补 {120-count} 条）" if prev else "完整 120 条（不勾选只测 6 条开发样本）"),variable=full)
    if prev:choice.config(state="disabled")
    choice.pack(anchor="w",pady=10)
    note=tk.StringVar(value="请输入 API 密钥，或使用 DEEPSEEK_API_KEY 环境变量。")
    ttk.Label(box,textvariable=note,wraplength=465).pack(anchor="w")
    q=queue.Queue()
    stop=threading.Event()
    state={"running":False,"closing":False}
    def cancel():
        stop.set()
        if state["running"]:note.set("正在停止，等待当前请求结束…")
    def close():
        if state["running"]:
            state["closing"]=True
            cancel()
        else:root.destroy()
    batch_was_full=[False]
    def start():
        key=entry.get().strip() or os.getenv("DEEPSEEK_API_KEY","")
        if not key:
            note.set("需要本机密钥，尚未发出请求。")
            return
        entry.delete(0,"end")
        batch=full.get()
        batch_was_full[0]=batch
        out=ROOT/"results/f14c"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        state["running"]=True
        stop.clear()
        for w in (button,choice,entry):w.config(state="disabled")
        note.set("正在核对评测集并请求首条…")
        def job():
            try:
                try:
                    with exclusive_batch(results,seen):
                        meta=collect(out,key,batch,stop,lambda i,n:q.put(("progress",f"已收到 {i}/{n} 条")),resume=prev,retry=True)
                except RuntimeError as exc:
                    if str(exc) not in ("busy","stale"):raise
                    q.put(("done","已有评测在运行或已有新结果。本次未发请求，请关闭窗口并核对进度。"))
                    return
                q.put(("done",f"{meta['status']} · 收到 {meta['responses']} 条，费用估计范围（元）{meta['estimated_cny_range'] or '未知'}\n{out}"))
            except Exception:q.put(("done","评测中断。请检查本地文件、目录权限及网络。"))
        threading.Thread(target=job,daemon=True).start()
    def pump():
        while not q.empty():
            kind,msg=q.get()
            note.set(msg)
            if kind=="done":
                state["running"]=False
                for w in (button,choice,entry):w.config(state="normal")
                if prev or batch_was_full[0] or snapshot(results)!=seen:
                    button.config(state="disabled")
                    choice.config(state="disabled")
                if state["closing"]:
                    root.destroy()
                    return
        root.after(120,pump)
    button=ttk.Button(box,text="开始联网评测（产生费用）",command=start)
    button.pack(side="left",pady=10)
    ttk.Button(box,text="停止",command=cancel).pack(side="right")
    root.protocol("WM_DELETE_WINDOW",close)
    entry.focus_set()
    pump()
    root.mainloop()

if __name__=="__main__":gui()

