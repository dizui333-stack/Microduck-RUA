"""Head-mounted RGB and a colour-only tracker. The controller never receives world poses."""
from dataclasses import dataclass
import math
import mujoco as mj
import numpy as np

FOV = 64
RADIUS = .052
COLORS = {"red": [1,.035,.035,1], "green": [.05,.92,.18,1]}


def arena(spec):
    # HOME orientation of jaw_soft. Camera looks along trunk +X at HOME, 20 deg down.
    theta = math.acos(.09201725)
    pitch = math.radians(20)
    spec.body("jaw_soft").add_camera(
        name="duck_eye",pos=[.006,0,-.074],fovy=FOV,
        xyaxes=[0,-1,0,math.sin(theta+pitch),0,math.cos(theta+pitch)])
    for color,rgba in COLORS.items():
        b=spec.worldbody.add_body(name=color,mocap=True,pos=[1,0,RADIUS])
        b.add_geom(name=color,type=mj.mjtGeom.mjGEOM_SPHERE,size=[RADIUS]*3,
                   rgba=rgba,contype=0,conaffinity=0,density=0)
    b=spec.worldbody.add_body(name="screen",mocap=True,pos=[0,0,-2])
    b.add_geom(type=mj.mjtGeom.mjGEOM_BOX,size=[.13,.13,.14],
               rgba=[.48,.50,.56,1],contype=0,conaffinity=0,density=0)
    spec.worldbody.add_geom(name="blue",type=mj.mjtGeom.mjGEOM_BOX,pos=[.70,-.37,.11],
                            size=[.115,.115,.11],rgba=[.06,.33,.98,1])
    for k in range(4):
        a=k*math.pi/2
        spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_BOX,
            pos=[2.1*math.cos(a),2.1*math.sin(a),.32],
            size=[.02,2.1,.32] if k%2==0 else [2.1,.02,.32],rgba=[.34,.43,.50,1])


def lighting(scene):
    m=scene.model
    m.vis.quality.offsamples=2
    m.vis.headlight.ambient[:]=.44
    m.vis.headlight.diffuse[:]=.62
    m.geom_rgba[scene.mapping.terrain_geom_id]=[.18,.235,.31,1]


def camera_image(renderer, data, camera="duck_eye", grid=False):
    opt=mj.MjvOption()
    opt.geomgroup[3]=0
    renderer.update_scene(data,camera=camera,scene_option=opt)
    if grid:
        for axis in (0,1):
            for k in range(-10,11):
                g=renderer.scene.geoms[renderer.scene.ngeom]
                renderer.scene.ngeom+=1
                xyz=np.array([0.,0.,.0001])
                xyz[axis]=.2*k
                size=np.array([2.1,2.1,.0001])
                size[axis]=.0007
                mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_BOX,size,xyz,np.eye(3).ravel(),
                                np.array([.32,.41,.50,1],np.float32))
    return renderer.render().copy()


def detect(rgb,color):
    if color not in COLORS:
        raise ValueError("unsupported target")
    r,g,b=rgb.astype(np.int16).transpose(2,0,1)
    a,c=(r,g) if color=="red" else (g,r)
    mask=(a>65)&(a>c*2)&(a>b*1.7)
    y,x=np.nonzero(mask)
    if x.size<10:
        return None
    h,w=mask.shape
    return float((x.mean()+.5)*2/w-1),float(x.size/(w*h))


def block_edges(rgb):
    r,g,b=rgb.astype(np.int16).transpose(2,0,1)
    _,x=np.nonzero((b>100)&(b>1.75*g)&(b>3*r))
    if len(x)<60:
        return None
    return tuple(float(v*2/rgb.shape[1]-1) for v in (x.min(),x.max()+1))


@dataclass
class VisualServo:
    """One short tool call at a time, using only the last camera measurement."""
    color: str
    follow_s: float = 0
    seen: bool = False
    missing: int = 0
    dwell: int = 0
    direction: int = 1
    grounded: bool = False
    previous_area: float = 0.
    stalled: int = 0
    align_count: int = 0
    extra_scans: int = 0

    def decide(self, obs, elapsed, block=None):
        if obs is None:
            return "observe", {}, "scan"
        frame=obs.observation_id
        def move(v,w,why):
            return "move",dict(vx=float(v),wz=float(np.clip(w,-.8,.8)),
                               duration_ms=300,observation_id=frame),why
        if not obs.visible:
            self.grounded=False
            self.dwell=0
            self.missing+=1
            if self.seen and self.missing<=3:
                return "stop",{}, "lost"
            if self.missing>42+self.extra_scans:
                return "finish",{"outcome":"lost"},"abort"
            if self.missing>25+self.extra_scans:
                return "stop",{},"brake"
            direction=self.direction if self.missing<10 else 1
            speed=.69 if self.missing<10 else (.8 if self.missing%4 else -.45)
            return move(0,speed*direction,"recover" if self.seen else "scan")
        self.extra_scans=0
        self.seen=True
        self.missing=0
        if not self.grounded:
            self.grounded=True
            return "ground",dict(query=self.color,observation_id=frame),"acquire"
        b,area=obs.bearing_x,obs.area_ratio
        if block and area<.019:
            left,right=block
            pad=(right-left)*.7
            if left-pad < b < right+pad:
                self.dwell=0
                safe=left-pad if b<(left+right)/2 else right+pad
                return move(.21 if abs(safe)<.36 else 0,-1.8*safe,"detour")
        if abs(b)>.08:
            self.direction=1 if b<0 else -1
        if abs(b)>(.46 if area>.019 else .27):
            self.dwell=0
            self.align_count+=1
            if self.align_count>=4 and abs(b)<.74 and area<.016:
                return move(.18,-1.55*b,"arc")
            return move(0,-1.65*b,"align")
        self.align_count=0
        if area<(.0175 if self.dwell else .020):
            self.dwell=0
            self.stalled=self.stalled+1 if area<=self.previous_area*1.03 else 0
            self.previous_area=area
            if self.stalled>=3:
                self.stalled=0
                return move(.25,.77*self.direction,"restart")
            return move(.21 if area<.015 else .115,-1.5*b,"approach")
        if area>.041:
            self.dwell=0
            return move(-.09,-b,"backoff")
        self.dwell+=1
        if self.dwell==1:
            return "stop",{},"brake"
        if self.dwell>=17 and elapsed>=self.follow_s:
            self.dwell=0
            return "finish",dict(outcome="success"),"verify"
        return "observe",{},"hold"
