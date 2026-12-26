"""Read-only review of recorded pre-decision frames and sanitized tool calls."""
import sys,json,base64,zlib,struct
from pathlib import Path
import numpy as np


def png(rgb):
    def chunk(k,b):
        return struct.pack(">I",len(b))+k+b+struct.pack(">I",zlib.crc32(k+b))
    h,w,c=rgb.shape
    assert c==3
    dat=b"".join(b"\0"+row.tobytes() for row in rgb)
    data=b"\x89PNG\r\n\x1a\n"+chunk(b'IHDR',struct.pack(">IIBBBBB",w,h,8,2,0,0,0))
    return base64.b64encode(data+chunk(b'IDAT',zlib.compress(dat))+chunk(b'IEND',b'')).decode()


def export(out,folders):
    rows=[]
    for path in folders:
        d=json.loads((path/"run.json").read_text(encoding="utf8"))
        with np.load(path/"trace.npz") as trace:
            rgb=trace["rgb"]
            for t,s in zip(d["turns"],d["snapshots"]):
                t["image"]=png(rgb[s["frame"]])
        d.pop("actions")
        d["id"]=path.name
        rows.append(d)
    template=Path(__file__).with_name("review_r11.html").read_text(encoding="utf8")
    out.write_text(template.replace("__DATA__",json.dumps(rows).replace("<",r"\u003c")),encoding="utf8")


if __name__=="__main__":
    export(Path(sys.argv[1]),[Path(p) for p in sys.argv[2:]])

