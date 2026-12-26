"""Render physical trajectory and the exact recorded RGB inputs, with Chinese telemetry."""
import argparse
import json
import subprocess
from pathlib import Path
import imageio_ffmpeg as ff
import mujoco as mj
import numpy as np
from .sim_scene import assemble_scene
from .sim_vision import arena,lighting,camera_image

TITLES={"search":"搜索视野外的红球","follow":"跟随移动的红球","recover":"遮挡后重新定位",
        "sequence":"先到绿球，再找红球","bypass":"绕开蓝色方块","lost":"目标消失后停止","green":"选择绿球"}
PHASES=dict(scan="转身搜索",recover="重新搜索",lost="失去目标",brake="停止前进",
            align="调整朝向",approach="接近目标",backoff="后退修正",arc="转弯接近",
            acquire="定位目标",hold="等待停稳",verify="确认到达",detour="绕开方块",
            restart="重新起步",timeout="超时退出",abort="停止搜索")
HEADER="""[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720
[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Main,Microsoft YaHei,25,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def stamp(n):
    cs=round(n*100/25)
    return f"0:{cs//6000:02d}:{cs//100%60:02d}.{cs%100:02d}"


def show(scene,r,folder):
    d=mj.MjData(scene.model)
    with np.load(folder/"trace.npz") as data:
        states=data["states"]
        rgb=data["rgb"]
    info=json.loads((folder/"run.json").read_text())
    cam=mj.MjvCamera()
    cam.azimuth=122
    cam.elevation=-27
    cam.distance=1.02
    j=0
    for i in range(4,len(states),4):
        row=states[i]
        d.qpos[:]=row[:scene.model.nq]
        d.mocap_pos[:]=row[scene.model.nq:-2].reshape(-1,3)
        mj.mj_forward(scene.model,d)
        while j+1<len(info["events"]) and i>=info["events"][j]["end"]:
            j+=1
        ev=info["events"][j]
        goal=ev["color"]
        target=d.mocap_pos[0 if goal=="red" else 1]
        aim=target[:2]-row[:2] if target[2]>0 else np.zeros(2)
        cam.lookat[:]=[*((row[:2]+aim*.32)),.10]
        cam.distance=max(.75,.45+np.linalg.norm(aim)*.95)
        canvas=np.zeros((720,1280,3),np.uint8)
        canvas[:]=[13,27,42]
        canvas[96:624,24:824]=camera_image(r,d,cam,True)
        k=(i+1)//5-1
        canvas[144:369,848:1248]=rgb[k][np.arange(225)[:,None]*144//225,np.arange(400)*256//400]
        canvas[433:624,848:1248]=[26,47,67]
        def point(p):
            return int(930+155*p[0]), int(568-100*p[1])
        def dot(x,y,radius,col):
            if 848+radius<x<1248-radius and 433+radius<y<624-radius:
                rr=np.arange(-radius,radius+1)**2
                canvas[y-radius:y+radius+1,x-radius:x+radius+1][rr[:,None]+rr<=radius**2]=col
        canvas[594:617,1021:1057]=[54,122,248]
        for pos in states[:i:3,:2]:
            x,y=point(pos)
            if 850<x<1246 and 435<y<622:
                canvas[y-1:y+2,x-1:x+2]=[111,196,216]
        dot(*point(row),6,[254,222,113])
        for p,col in zip(d.mocap_pos[:2],([255,71,75],[70,220,142])):
            if p[2]>0:
                dot(*point(p),6,col)
        hit=info["detections"][k]["visible"]
        if hit:
            canvas[141:144,848:1248]=[66,229,201]
        yield canvas,ev["phase"],goal,hit,i/50,info["report"]


def render(root,out,cases):
    scene=assemble_scene(decorate=arena)
    lighting(scene)
    scene.model.vis.global_.offwidth=800
    scene.model.vis.global_.offheight=528
    out.parent.mkdir(parents=True,exist_ok=True)
    raw=out.with_suffix(".silent.mp4")
    writer=ff.write_frames(str(raw),(1280,720),fps=25,codec="libx264",quality=8,
                           output_params=["-threads","3"])
    writer.send(None)
    subs=[HEADER]
    def label(lo,hi,x,y,size,text,color="F1F7FC"):
        style=rf"{{\pos({x},{y})\fs{size}\c&H{bytes.fromhex(color)[::-1].hex()}&}}"
        subs.append(f"Dialogue: 0,{stamp(lo)},{stamp(hi)},Main,,0,0,0,,{style}{text}\n")
    n=0
    try:
        with mj.Renderer(scene.model,528,800) as renderer:
            for idx,case in enumerate(cases,1):
                start=n
                print(case,flush=True)
                for im,phase,goal,hit,t,report in show(scene,renderer,root/case):
                    writer.send(im)
                    label(n,n+1,30,648,29,PHASES[phase],"5AE1C7")
                    label(n,n+1,287,653,22,f"仿真时间   {t:05.2f} s")
                    label(n,n+1,850,648,25,("红球" if goal=="red" else "绿球")+
                          ("    /    画面可见" if hit else "    /    未检出"))
                    n+=1
                for _ in range(25):
                    writer.send(im)
                end=n+25
                ok=report["success"]
                text=(f"到达并停稳    /    距离 {report['judge']['final_distance_m']:.2f} m" if ok else
                      "目标未找到，已停止" if report["safe_exit"] else "未完成")
                label(n,end,30,648,29,text,"5AE1C7" if ok else "FFD172")
                label(start,end,26,24,37,f"{idx:02}    {TITLES[case]}")
                label(start,end,850,32,25,"Microduck    /    MuJoCo    ·    2×","80DFD3")
                label(start,end,850,99,21,"头部相机    /    RGB    ·    10 Hz","AEC8DA")
                label(start,end,850,389,21,"轨迹回放    /    仅供评测","AEC8DA")
                n=end
    finally:
        writer.close()
    script=out.with_suffix(".ass")
    script.write_text("".join(subs),encoding="utf8")
    subprocess.run([ff.get_ffmpeg_exe(),"-loglevel","error","-y","-i",raw.name,
                    "-vf","ass="+script.name,"-c:v","libx264","-threads","3","-crf","18",
                    "-movflags","+faststart",out.name],cwd=out.parent,check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("duckagent/results/nav"))
    p.add_argument("--out",type=Path,default=Path("work/Microduck.mp4"))
    p.add_argument("--cases",nargs="+",default=["search","recover","follow","bypass","sequence","lost"])
    a=p.parse_args()
    render(a.root,a.out,a.cases)
