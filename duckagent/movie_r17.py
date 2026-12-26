"""Render R17 recorded physics states; no API calls or regenerated decisions."""
from pathlib import Path
import json,sys,subprocess
import imageio_ffmpeg as ff
import numpy as np
import mujoco as mj
from .nav_video import HEADER,stamp
from .sim_scene import assemble_scene
from .sim_vision import arena,lighting,camera_image

CLIPS=[
 ("live","condition","DeepSeek 条件决策","如果看见红球就去红球，否则去绿球","实际请求   /   3.02 秒"),
 ("verified","switch","途中改令","先去绿球，前进途中改去红球","本地规则   /   版本切换"),
 ("verified","fallback","失视后按授权替代","去红球，找不到就改去绿球","本地规则   /   红球移出场景"),
 ("live","unseen","选择视野外的目标","靠近视野之外的那一颗球","实际请求   /   3.97 秒")]
def render(root):
    scene=assemble_scene(decorate=arena)
    lighting(scene)
    model=scene.model
    model.vis.global_.offwidth=800
    model.vis.global_.offheight=480
    d=mj.MjData(model)
    cam=mj.MjvCamera()
    cam.azimuth=121
    cam.elevation=-26
    cam.distance=1.36
    writer=ff.write_frames(str(root/"demo.raw.mp4"),(1280,720),fps=25,codec="libx264",quality=8,output_params=["-threads","3"])
    writer.send(None)
    sub=[HEADER]
    def label(i,j,x,y,size,text,color="F2F7FC"):
        style=rf"{{\pos({x},{y})\fs{size}\c&H{bytes.fromhex(color)[::-1].hex()}&}}"
        sub.append(f"Dialogue: 0,{stamp(i)},{stamp(j)},Main,,0,0,0,,{style}{text}\n")
    teal,dim="60E4C6","B1C7D9"
    n=0
    with mj.Renderer(model,480,800) as outer, mj.Renderer(model,216,384) as eye:
        for index,(group,name,title,command,caption) in enumerate(CLIPS,1):
            p=root/group/name
            log=json.loads((p/"run.json").read_text(encoding="utf8"))
            assert log["passed"]
            with np.load(p/"trace.npz") as z:
                states=z["states"]
            start=n
            for i in list(range(3,len(states)-1,4))+[len(states)-1]:
                row=states[i]
                d.qpos[:]=row[:model.nq]
                d.mocap_pos[:]=row[model.nq:-2].reshape(-1,3)
                mj.mj_forward(model,d)
                cam.lookat[:]=[*(row[:2]*.78+np.array([.58,.54])*.22),.11]
                frame=np.empty((720,1280,3),np.uint8)
                frame[:]=[11,24,38]
                frame[123:603,24:824]=camera_image(outer,d,cam,True)
                frame[165:381,856:1240]=camera_image(eye,d)
                frame[682:687,26:1254]=[42,64,87]
                frame[682:687,26:26+int((i+1)/len(states)*1228)]=[96,228,198]
                skills=[e for e in log["events"] if e["status"]=="skill" and e["tick"]<=i]
                if not skills:
                    status="等待回复   /   零速保持"
                elif name=="switch" and 50<=i<269:
                    status="撤销旧目标   /   等待停稳"
                else:
                    e=skills[-1]
                    status=("定位" if e["skill"]=="find" else "靠近")+("红球" if e["target"]=="red" else "绿球")
                label(n,n+1,27,628,30,status,teal)
                label(n,n+1,593,634,22,f"仿真时间    {(i+1)*.02:05.2f} s",dim)
                writer.send(frame)
                n+=1
            end=n+38
            for _ in range(38):
                writer.send(frame)
            label(start,end,25,22,33,f"Microduck   /   R17      {index:02}    {title}")
            label(start,end,27,73,25,command,dim)
            label(start,end,856,32,23,"MuJoCo    ·    轨迹回放    ·    2×",teal)
            label(start,end,856,124,22,"头部相机   /   按姿态重渲染",dim)
            label(start,end,856,412,23,caption,teal)
            label(start,end,856,468,21,"本地权限检查    →    技能执行",dim)
            label(start,end,856,510,21,"ONNX   50 Hz    /    CPU",dim)
            label(start,end,856,552,21,"停车验证    ·    连续低速 1 秒",dim)
            label(n,end,27,628,30,"目标完成   /   已验证停稳",teal)
            n=end
    writer.close()
    (root/"demo.ass").write_text("".join(sub),encoding="utf8")
    subprocess.run([ff.get_ffmpeg_exe(),"-loglevel","error","-y","-i","demo.raw.mp4","-vf","ass=demo.ass",
        "-threads","3","-c:v","libx264","-crf","18","-movflags","+faststart","R17.mp4"],cwd=root,check=True)
    print(n,n/25)
if __name__=="__main__":
    render(Path(sys.argv[1]))
