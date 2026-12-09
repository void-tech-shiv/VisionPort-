"""Session 17: Pascal VOC annotations and PyTorch detection datasets."""
from pathlib import Path
from collections import defaultdict
import math
import xml.etree.ElementTree as ET
import zipfile

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

def extract_archive(archive, root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            if not (root / member.filename).resolve().is_relative_to(root):
                raise ValueError("Unsafe ZIP path: " + member.filename)
        z.extractall(root)

def discover(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    paths = sorted(p for p in root.rglob("*") if p.is_file())
    images = [p for p in paths if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
    xmls = [p for p in paths if p.suffix.lower() == ".xml"]
    index, stems = defaultdict(list), defaultdict(list)
    for p in images:
        index[p.name.casefold()].append(p)
        stems[p.stem.casefold()].append(p)
    records, issues, used = [], [], set()
    for xml in xmls:
        try:
            node = ET.parse(xml).getroot()
            if node.tag.lower() != "annotation":
                raise ValueError("Not a VOC annotation")
            filename = (node.findtext("filename") or "").strip().replace("\\", "/")
            folder = (node.findtext("folder") or "").strip().replace("\\", "/")
            candidates = index[Path(filename).name.casefold()] if filename else stems[xml.stem.casefold()]
            if len(candidates) > 1:
                for clue in (folder, str(Path(filename).parent)):
                    if clue not in ("", "."):
                        matches = [p for p in candidates if p.parent.as_posix().casefold().endswith("/"+clue.casefold()) or clue.casefold() in [v.casefold() for v in p.parts[:-1]]]
                        if matches:
                            candidates = matches
            if len(candidates) != 1 or candidates[0] in used:
                raise ValueError("Missing, ambiguous or duplicate image match")
            image = candidates[0]
            with Image.open(image) as im:
                im.verify()
            objects = []
            for obj in node.findall("object"):
                name = (obj.findtext("name") or "").strip()
                box = obj.find("bndbox")
                try:
                    values = [float(box.findtext(k)) for k in ("xmin","ymin","xmax","ymax")]
                    if not name or not all(map(math.isfinite, values)):
                        raise ValueError("Invalid annotation")
                    objects.append((name, values))
                except (AttributeError, TypeError, ValueError):
                    issues.append(f"{xml}: invalid object skipped")
            records.append({"image": image, "annotation": xml, "objects": objects})
            used.add(image)
        except (ET.ParseError, OSError, ValueError) as exc:
            issues.append(f"{xml}: {exc}")
    names = sorted({name for rec in records for name, _ in rec["objects"]})
    stats = {"images": len(images), "xml": len(xmls),
             "html": sum(p.suffix.lower() in {".html",".htm"} for p in paths),
             "matched": len(records), "unmatched_xml": len(xmls)-len(records),
             "issues": issues}
    return records, {name:i+1 for i,name in enumerate(names)}, stats

class IDDDataset(Dataset):
    def __init__(self, records, mapping, voc_one_based=True):
        self.records, self.mapping = records, mapping
        self.voc_one_based = voc_one_based

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        rec = self.records[index]
        with Image.open(rec["image"]) as im:
            image = im.convert("RGB")
        w,h = image.size
        boxes, labels = [], []
        for name, (x1,y1,x2,y2) in rec["objects"]:
            x1,y1 = max(0,x1-int(self.voc_one_based)),max(0,y1-int(self.voc_one_based))
            x2,y2 = min(w,x2),min(h,y2)
            if x2>x1 and y2>y1:
                boxes.append([x1,y1,x2,y2])
                labels.append(self.mapping[name])
        boxes = torch.tensor(boxes,dtype=torch.float32).reshape(-1,4)
        labels = torch.tensor(labels,dtype=torch.int64)
        return to_tensor(image), {"boxes":boxes,"labels":labels,
            "image_id":torch.tensor([index]),
            "area":(boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1]),
            "iscrowd":torch.zeros(len(labels),dtype=torch.int64)}

def detection_collate_fn(batch):
    images,targets = zip(*batch)
    return list(images),list(targets)
