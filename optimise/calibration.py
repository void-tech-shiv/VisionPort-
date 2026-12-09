"""Prepare real COCO-format images for INT8 PTQ, preserving checkpoint class IDs."""
import argparse
import json
import math
import random
import shutil
from collections import defaultdict
from pathlib import Path

def prepare(annotation,images,output,weights,aliases):
    import yaml
    from PIL import Image
    from ultralytics import YOLO
    from optimise.artefacts import names_of
    names = names_of(YOLO(str(weights)))
    lookup = {v.casefold():k for k,v in names.items()}
    coco = json.loads(Path(annotation).read_text(encoding="utf-8"))
    mapping = {}
    for cat in coco["categories"]:
        name=cat["name"].strip().casefold()
        target=aliases.get(name,name)
        if target not in lookup:
            raise ValueError(f"Category {name!r} not in checkpoint; use a matching trained checkpoint or explicit --alias source=target (proxy only).")
        mapping[cat["id"]]=lookup[target]
    # Avoid silently merging distinct semantic classes.
    if len(set(mapping.values()))!=len(mapping):
        raise ValueError("Multiple dataset categories map to one model class. Use a correctly trained checkpoint.")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output must be empty to prevent stale split files")
    index=defaultdict(list)
    for path in images.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".jpg",".jpeg",".png",".bmp"}:
            index[path.name.casefold()].append(path)
    ann=defaultdict(list)
    for row in coco["annotations"]:
        ann[row["image_id"]].append(row)
    records=[]
    used=set()
    for row in sorted(coco["images"],key=lambda x:x["id"]):
        filename=Path(row["file_name"].replace("\\","/")).name
        matches=index[filename.casefold()]
        if len(matches)!=1 or matches[0] in used:
            raise ValueError(f"Missing, duplicate or ambiguous image: {filename}")
        path=matches[0]
        with Image.open(path) as im:
            im.load()
            w,h=im.size
        if (w,h)!=(row["width"],row["height"]):
            raise ValueError(f"Image dimensions differ: {filename}")
        lines=[]
        for obj in ann[row["id"]]:
            if obj.get("iscrowd",0):
                continue
            x,y,bw,bh=map(float,obj["bbox"])
            if not all(map(math.isfinite,(x,y,bw,bh))) or min(x,y)<0 or min(bw,bh)<=0 or x+bw>w or y+bh>h:
                raise ValueError(f"Invalid box: annotation {obj.get('id')}")
            if obj["category_id"] not in mapping:
                raise ValueError("Unknown annotation category")
            lines.append(f"{mapping[obj['category_id']]} {(x+bw/2)/w:.8f} {(y+bh/2)/h:.8f} {bw/w:.8f} {bh/h:.8f}")
        records.append((row["id"],path,lines))
        used.add(path)
    if set(ann)-{r[0] for r in records}:
        raise ValueError("Annotations refer to missing image records")
    if len(records)<2:
        raise ValueError("At least two real images required")
    random.Random(42).shuffle(records)
    cut=max(1,int(len(records)*0.8))
    counts={}
    for split,rows in (("calibration",records[:cut]),("test",records[cut:])):
        imdir,labdir=output/"images"/split,output/"labels"/split
        imdir.mkdir(parents=True,exist_ok=True)
        labdir.mkdir(parents=True,exist_ok=True)
        for id,path,lines in rows:
            name=f"{id}{path.suffix.lower()}"
            shutil.copy2(path,imdir/name)
            (labdir/f"{id}.txt").write_text("\n".join(lines),encoding="utf-8")
        counts[split]=len(rows)
    config={"path":str(output.resolve()),"train":"images/calibration","val":"images/calibration",
            "test":"images/test","names":names}
    yaml_path=output/"idd_int8.yaml"
    yaml_path.write_text(yaml.safe_dump(config,sort_keys=False),encoding="utf-8")
    (output/"split_report.json").write_text(json.dumps({"counts":counts,"category_to_checkpoint":mapping,
        "aliases":aliases,"split_seed":42,"note":"Random classroom split; sequence leakage possible"},indent=2))
    return yaml_path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations",type=Path,required=True)
    p.add_argument("--images",type=Path,required=True)
    p.add_argument("--output",type=Path,default=Path("runs/calibration"))
    p.add_argument("--weights",default="yolov8n.pt")
    p.add_argument("--alias",action="append",default=[],help="Explicit source=target class alias")
    a=p.parse_args()
    aliases=dict(pair.casefold().split("=",1) for pair in a.alias)
    print(prepare(a.annotations,a.images,a.output,a.weights,aliases))

if __name__=="__main__":
    main()
