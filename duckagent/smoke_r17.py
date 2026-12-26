"""Offline desktop smoke test. Capture only the test application's client area."""
import sys,time,tkinter as tk,json,base64
from pathlib import Path
from .lab_r17 import Lab
from .replay_r11 import png

def capture(root,out):
    import ctypes as c,numpy as np
    from ctypes import wintypes as w
    u,g=c.windll.user32,c.windll.gdi32
    hwnd=w.HWND(root.winfo_id())
    for f in (u.GetDC,g.CreateCompatibleDC,g.CreateCompatibleBitmap,g.SelectObject):
        f.restype=c.c_void_p
    width,height=root.winfo_width(),root.winfo_height()
    dc=w.HDC(u.GetDC(hwnd))
    dest=w.HDC(g.CreateCompatibleDC(dc))
    bmp=w.HANDLE(g.CreateCompatibleBitmap(dc,width,height))
    old=w.HANDLE(g.SelectObject(dest,bmp))
    try:
        if not u.PrintWindow(hwnd,dest,3):
            raise RuntimeError("capture failed")
        g.SelectObject(dest,old)
        arr=np.empty((height,width,4),dtype=np.uint8)
        header=(c.c_int*10)(40,width,-height,32<<16|1,0,0,0,0,0,0)
        if g.GetDIBits(dest,bmp,0,height,c.c_void_p(arr.ctypes.data),header,0)!=height:
            raise RuntimeError("read failed")
        rgb=arr[:,:,2::-1].copy()
        out.write_bytes(base64.b64decode(png(rgb)))
    finally:
        g.DeleteObject(bmp)
        g.DeleteDC(dest)
        u.ReleaseDC(hwnd,dc)

def test(folder):
    root=tk.Tk()
    app=Lab(root)
    start=time.monotonic()
    phases=[]
    def step():
        msg=app.status.cget("text")
        log=app.log.get("1.0","end")
        if time.monotonic()-start>45 or "异常" in msg or "未通过" in msg:
            print(phases,log)
            app.close()
            return
        stage=len(phases)
        if stage==0 and app.ready and app.images:
            app.fill("去那颗球")
            app.send_button.invoke()
            phases.append("ready")
        elif stage==1 and "明确" in msg:
            app.fill("绿球")
            app.submit()
            phases.append("ask")
        elif stage==2 and "approach" in log and app.frame[0]>=60:
            root.update_idletasks()
            capture(root,folder/"window.png")
            app.fill("改去红球")
            app.submit()
            phases.append("green")
        elif stage==3 and "红球" in app.target.cget("text") and "cancelled" in log:
            app.stop_button.invoke()
            phases.append("switch")
        elif stage==4 and "已停止" in msg:
            app.scene.current(2)
            app.reset()
            phases.append("stop")
        elif stage==5 and app.ready and not app.resetting and app.frame[0]==0:
            phases.append("reset")
            app.close()
            return
        root.after(70,step)
    root.after(80,step)
    root.after(52000,app.close)
    root.mainloop()
    report=dict(phases=phases,calls=app.cloud.calls,thread_stopped=not app.worker.is_alive())
    (folder/"desktop.json").write_text(json.dumps(report))
    print(report)
    assert len(phases)==6 and not app.cloud.calls and not app.worker.is_alive()

if __name__=="__main__":
    test(Path(sys.argv[1]))

