"""Sessions 17–18: audit, training, validation and checkpointing."""
import argparse
import json
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import torch
from torch.utils.data import DataLoader, random_split
from train.dataset import IDDDataset, detection_collate_fn, discover, extract_archive
from train.model import build_model

def draw(image,target,mapping,path,threshold=0.5):
    fig,ax = plt.subplots(figsize=(12,7))
    ax.imshow(image.permute(1,2,0).cpu())
    inverse = {v:k for k,v in mapping.items()}
    scores = target.get("scores")
    for i,(box,label) in enumerate(zip(target["boxes"],target["labels"])):
        score = float(scores[i]) if scores is not None else None
        if score is not None and score<threshold:
            continue
        x1,y1,x2,y2 = box.tolist()
        color = "lime" if scores is not None else "red"
        ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,color=color))
        name = inverse.get(int(label),"unknown")
        ax.text(x1,y1,name if score is None else f"{name}: {score:.2f}",color="black",
                bbox={"facecolor":color,"pad":1})
    ax.axis("off")
    fig.savefig(path,bbox_inches="tight")
    plt.close(fig)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data/idd_voc"))
    p.add_argument("--zip",type=Path)
    p.add_argument("--output",type=Path,default=Path("runs/idd"))
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--batch-size",type=int,default=2)
    p.add_argument("--workers",type=int,default=0)
    p.add_argument("--min-size",type=int,default=800)
    p.add_argument("--max-size",type=int,default=1333)
    p.add_argument("--device",choices=["auto","cuda","cpu"],default="auto")
    p.add_argument("--zero-based",action="store_true")
    p.add_argument("--audit-only",action="store_true")
    p.add_argument("--resume",type=Path)
    p.add_argument("--no-pretrained",action="store_true")
    args = p.parse_args()
    if args.epochs<1 or args.batch_size<1 or args.workers<0 or not 0<args.min_size<=args.max_size:
        p.error("Invalid training settings")
    args.output.mkdir(parents=True,exist_ok=True)
    if args.zip:
        extract_archive(args.zip,args.data)
    records,mapping,stats = discover(args.data)
    print(json.dumps(stats,indent=2))
    print("Classes (background=0):",mapping)
    (args.output/"audit.json").write_text(json.dumps({"stats":stats,"class_to_id":mapping},indent=2),encoding="utf-8")
    if not records or not mapping:
        raise RuntimeError("Provide real IDD VOC images and XML annotations; existing COCO samples are not the IDD ZIP.")
    dataset = IDDDataset(records,mapping,not args.zero_based)
    for i in range(len(dataset)):
        image,target = dataset[i]
        if len(target["boxes"]):
            draw(image,target,mapping,args.output/"ground_truth.png")
            break
    else:
        raise RuntimeError("No valid bounding boxes")
    if args.audit_only:
        print("Inspect ground_truth.png before training.")
        return
    if len(dataset)<2:
        raise RuntimeError("At least two matched images required")
    torch.manual_seed(42)
    n = max(1,int(0.8*len(dataset)))
    train_set,val_set = random_split(dataset,[n,len(dataset)-n],generator=torch.Generator().manual_seed(42))
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    print("Device:",device,torch.cuda.get_device_name(0) if device.type=="cuda" else "")
    print("Train/validation:",len(train_set),len(val_set))
    train_loader = DataLoader(train_set,batch_size=args.batch_size,shuffle=True,num_workers=args.workers,collate_fn=detection_collate_fn)
    val_loader = DataLoader(val_set,batch_size=1,shuffle=False,num_workers=args.workers,collate_fn=detection_collate_fn)
    images,targets = next(iter(train_loader))
    print("Batch shapes:",[(tuple(im.shape),tuple(t["boxes"].shape)) for im,t in zip(images,targets)])
    config = {"min_size":args.min_size,"max_size":args.max_size,"voc_one_based":not args.zero_based}
    model = build_model(len(mapping)+1,not args.no_pretrained and args.resume is None,args.min_size,args.max_size).to(device)
    optimizer = torch.optim.SGD(model.parameters(),lr=0.005,momentum=0.9,weight_decay=0.0005)
    history,start = [],0
    if args.resume:
        saved = torch.load(args.resume,map_location=device,weights_only=True)
        if saved["class_to_id"]!=mapping or saved["model_config"]!=config:
            raise ValueError("Checkpoint classes or model configuration differ")
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        history,start = saved["training_history"],saved["epoch"]
    checkpoint = args.output/"fasterrcnn_idd_checkpoint.pth"
    for epoch in range(start,start+args.epochs):
        model.train()
        total,begin = 0.0,time.perf_counter()
        for batch,(images,targets) in enumerate(train_loader,1):
            images = [im.to(device) for im in images]
            targets = [{k:v.to(device) for k,v in t.items()} for t in targets]
            optimizer.zero_grad()
            losses = model(images,targets)
            loss = sum(losses.values())
            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite loss: inspect annotations and learning rate")
            loss.backward()
            optimizer.step()
            total += loss.item()
            if batch==1 or batch%10==0:
                print(f"Epoch {epoch+1}, batch {batch}/{len(train_loader)}:",{k:round(v.item(),4) for k,v in losses.items()})
        if device.type=="cuda":
            torch.cuda.synchronize()
        row = {"epoch":epoch+1,"average_loss":total/len(train_loader),"time_seconds":time.perf_counter()-begin}
        history.append(row)
        print(row)
        torch.save({"epoch":epoch+1,"model_state_dict":model.state_dict(),
                    "optimizer_state_dict":optimizer.state_dict(),"class_to_id":mapping,
                    "class_names":list(mapping),"model_config":config,"training_history":history},checkpoint)
    (args.output/"history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
    fig,ax = plt.subplots()
    ax.plot([r["epoch"] for r in history],[r["average_loss"] for r in history],marker="o")
    ax.set(xlabel="Epoch",ylabel="Average training loss",title="VisionPort Faster R-CNN")
    ax.grid(True)
    fig.savefig(args.output/"training_loss.png")
    plt.close(fig)
    # Verify that the saved training state can be restored.
    saved = torch.load(checkpoint,map_location="cpu",weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    optimizer.load_state_dict(saved["optimizer_state_dict"])
    del saved
    model.eval()
    predictions = []
    with torch.no_grad():
        for i,(images,_) in enumerate(val_loader):
            prediction = {k:v.cpu() for k,v in model([images[0].to(device)])[0].items()}
            predictions.append({k:v.tolist() for k,v in prediction.items()})
            if i==0:
                draw(images[0],prediction,mapping,args.output/"validation_prediction.png")
    (args.output/"validation_predictions.json").write_text(json.dumps(predictions),encoding="utf-8")
    print("Checkpoint reloaded:",checkpoint,"Validation images:",len(predictions))
    print("Training loss and confidence are not validation mAP.")

if __name__=="__main__":
    main()
