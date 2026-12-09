"""VisionPort Sessions 7, 11–14: checkpoint, ONNX and TensorRT lifecycle."""
import argparse
import csv
import json
import shutil
import time
import zipfile
from collections import Counter
from pathlib import Path

ROLES = {".pt":"PyTorch checkpoint", ".pth":"PyTorch state checkpoint",
         ".onnx":"Portable graph", ".engine":"TensorRT engine", ".plan":"Raw TensorRT plan"}
SKIP = {".git",".venv","venv","__pycache__","data","node_modules"}
def inventory(root):
    import os
    rows = []
    for folder, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP)
        for name in sorted(names):
            p = Path(folder)/name
            if p.suffix.lower() in ROLES:
                rows.append({"path":str(p),"bytes":p.stat().st_size,"role":ROLES[p.suffix.lower()]})
    return rows

def names_of(model):
    names = model.names
    return {int(k):str(v) for k,v in (names.items() if isinstance(names,dict) else enumerate(names))}

def checkpoint_info(weights):
    from ultralytics import YOLO
    model = YOLO(str(weights)) # trusted official/local checkpoints only
    net = model.model
    params = sum(p.numel() for p in net.parameters())
    ckpt = model.ckpt or {}
    return {"checkpoint_keys":sorted(ckpt),"epoch":ckpt.get("epoch"),
            "optimizer_present":ckpt.get("optimizer") is not None,
            "parameters":params,"trainable":sum(p.numel() for p in net.parameters() if p.requires_grad),
            "dtype":str(next(net.parameters()).dtype),
            "weight_memory_bytes":{k:int(params*v) for k,v in {"FP32":4,"FP16":2,"INT8":1,"INT4":0.5}.items()},
            "layers":[{"index":i,"type":type(layer).__name__,"parameters":sum(p.numel() for p in layer.parameters())}
                      for i,layer in enumerate(net.model)],
            "names":names_of(model)}

def graph_info(path):
    import onnx
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    def tensors(items):
        return [{"name":t.name,"shape":[d.dim_value or d.dim_param for d in t.type.tensor_type.shape.dim],
                 "dtype":onnx.TensorProto.DataType.Name(t.type.tensor_type.elem_type)} for t in items]
    return {"valid":True,"ir":graph.ir_version,"opsets":{x.domain:x.version for x in graph.opset_import},
            "inputs":tensors(graph.graph.input),"outputs":tensors(graph.graph.output),
            "nodes":len(graph.graph.node),"operators":dict(Counter(n.op_type for n in graph.graph.node)),
            "initializers":len(graph.graph.initializer)}

def cuda_check():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Enable an NVIDIA CUDA GPU before building or benchmarking engines.")
    return {"gpu":torch.cuda.get_device_name(0),"cuda":torch.version.cuda,
            "torch":torch.__version__,"capability":list(torch.cuda.get_device_capability(0))}

def inspect_engine(path):
    import tensorrt as trt
    cuda_check()
    blob = Path(path).read_bytes()
    meta = {}
    n = int.from_bytes(blob[:4],"little")
    if 0<n<=len(blob)-4:
        try:
            candidate = json.loads(blob[4:4+n])
            if isinstance(candidate,dict):
                meta,blob = candidate,blob[4+n:]
        except (ValueError,UnicodeError):
            pass
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(blob)
    if engine is None:
        raise RuntimeError("Engine cannot be deserialized on this GPU/TensorRT version")
    return {"tensorrt":trt.__version__,"metadata":meta,
            "tensors":[{"name":name,"shape":list(engine.get_tensor_shape(name)),
                        "dtype":str(engine.get_tensor_dtype(name)),"mode":str(engine.get_tensor_mode(name))}
                       for name in (engine.get_tensor_name(i) for i in range(engine.num_io_tensors))]}

def export_onnx(weights,out,imgsz):
    from ultralytics import YOLO
    import onnxruntime as ort
    import numpy as np
    import torch
    model = YOLO(str(weights))
    path = Path(model.export(format="onnx",imgsz=imgsz,batch=1,opset=12,
                            simplify=True,dynamic=False,nms=False,device="cpu"))
    dest = out/"yolov8n.onnx"
    if path.resolve()!=dest.resolve():
        shutil.copy2(path,dest)
    info = graph_info(dest)
    session = ort.InferenceSession(str(dest),providers=["CPUExecutionProvider"])
    x = np.random.default_rng(42).random((1,3,imgsz,imgsz),dtype=np.float32)
    model.model.float().cpu().eval()
    with torch.inference_mode():
        expected = model.model(torch.from_numpy(x))
        if isinstance(expected,(tuple,list)):
            expected = expected[0]
        expected = expected.detach().numpy()
    actual = session.run(None,{session.get_inputs()[0].name:x})[0]
    if expected.shape!=actual.shape:
        raise RuntimeError(f"PyTorch/ONNX output shape mismatch: {expected.shape} vs {actual.shape}")
    info["smoke_test"]={"shape":list(actual.shape),"provider":"CPUExecutionProvider",
        "max_absolute_difference":float(np.max(np.abs(expected-actual))),
        "allclose":bool(np.allclose(expected,actual,rtol=1e-3,atol=1e-3))}
    (out/"onnx_report.json").write_text(json.dumps(info,indent=2))
    if not info["smoke_test"]["allclose"]:
        raise RuntimeError("ONNX numerical consistency check failed; inspect onnx_report.json")
    return info

def build_engines(onnx_path,out,workspace,weights,imgsz):
    import tensorrt as trt
    import onnx
    env = cuda_check()
    if trt.__version__.split(".")[0]!="10":
        raise RuntimeError("Classroom builder uses TensorRT 10.x FP16 flags; install a compatible 10.x release.")
    graph_info(onnx_path)
    if workspace<=0:
        raise ValueError("workspace must be positive")
    from ultralytics import YOLO
    model = YOLO(str(weights))
    graph = onnx.load(str(onnx_path))
    metadata = {p.key:p.value for p in graph.metadata_props}
    # Preserve the original checkpoint's class IDs for validation.
    meta = {"names":names_of(model),"task":"detect","stride":32,"batch":1,
            "imgsz":[imgsz,imgsz],"args":{"nms":False,"dynamic":False}}
    if "names" in metadata:
        import ast
        graph_names = ast.literal_eval(metadata["names"])
        if {int(k):v for k,v in graph_names.items()}!=meta["names"]:
            raise ValueError("ONNX and checkpoint class mappings differ")
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1<<int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network,logger)
    if not parser.parse(Path(onnx_path).read_bytes()):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    if network.num_inputs!=1 or tuple(network.get_input(0).shape)!=(1,3,imgsz,imgsz):
        raise ValueError("Expected static YOLO input [1,3,imgsz,imgsz]")
    report = {"environment":env,"tensorrt":trt.__version__,"workspace_gib":workspace,"engines":{}}
    for precision in ("fp32","fp16"):
        if precision=="fp16" and not builder.platform_has_fast_fp16:
            raise RuntimeError("GPU does not report fast FP16 support")
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,int(workspace*1024**3))
        config.clear_flag(trt.BuilderFlag.TF32)
        config.clear_flag(trt.BuilderFlag.FP16)
        if precision=="fp16":
            config.set_flag(trt.BuilderFlag.FP16)
        serialized = builder.build_serialized_network(network,config)
        if serialized is None:
            raise RuntimeError(f"{precision} compilation failed")
        raw = bytes(serialized)
        plan = out/f"yolov8n_{precision}.plan"
        plan.write_bytes(raw)
        # Ultralytics needs the original class metadata for predict/val.
        header = json.dumps(meta).encode("utf-8")
        engine = out/f"yolov8n_{precision}.engine"
        engine.write_bytes(len(header).to_bytes(4,"little")+header+raw)
        report["engines"][precision]={"bytes":engine.stat().st_size,"io":inspect_engine(engine)}
    a,b = (report["engines"][k]["bytes"] for k in ("fp32","fp16"))
    report["fp16_size_reduction_percent"] = 100*(1-b/a)
    (out/"engine_report.json").write_text(json.dumps(report,indent=2))
    return report

def export_int8(weights,data,out,imgsz,workspace):
    from ultralytics import YOLO
    cuda_check()
    import yaml
    config = yaml.safe_load(Path(data).read_text())
    if config["val"]==config["test"]:
        raise ValueError("Calibration and test splits must differ")
    model = YOLO(str(weights))
    path = Path(model.export(format="engine",quantize=8,data=str(Path(data).resolve()),
                            split="val",fraction=1.0,imgsz=imgsz,batch=1,device=0,
                            workspace=workspace,nms=False,verbose=True))
    dest = out/"yolov8n_int8.engine"
    if path.resolve()!=dest.resolve():
        shutil.copy2(path,dest)
    report = {"bytes":dest.stat().st_size,"environment":cuda_check(),"io":inspect_engine(dest)}
    (out/"int8_report.json").write_text(json.dumps(report,indent=2))
    return report

def compare(weights,out,data,imgsz,iterations,warmup):
    import numpy as np
    import torch
    import yaml
    from ultralytics import YOLO
    env = cuda_check()
    if iterations<1 or warmup<1:
        raise ValueError("Positive iterations and warmup required")
    cfg = yaml.safe_load(Path(data).read_text())
    root = Path(cfg["path"])
    images = sorted(p for p in (root/cfg["test"]).rglob("*") if p.suffix.lower() in {".jpg",".png",".jpeg",".bmp"})
    if not images:
        raise ValueError("No held-out test images")
    models = {"PyTorch_FP32":Path(weights),"TensorRT_FP32":out/"yolov8n_fp32.engine",
              "TensorRT_FP16":out/"yolov8n_fp16.engine","TensorRT_INT8":out/"yolov8n_int8.engine"}
    missing = [str(p) for p in models.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Build all models first: "+", ".join(missing))
    report = []
    for name,path in models.items():
        model = YOLO(str(path),task="detect")
        options = dict(imgsz=imgsz,device=0,conf=0.25,verbose=False,rect=False)
        for i in range(warmup):
            model.predict(str(images[i%len(images)]),**options)
        torch.cuda.synchronize()
        times = []
        for i in range(iterations):
            torch.cuda.synchronize()
            t = time.perf_counter()
            prediction = model.predict(str(images[i%len(images)]),**options)
            torch.cuda.synchronize()
            times.append((time.perf_counter()-t)*1000)
            if i==0:
                prediction[0].save(filename=str(out/f"{name}_prediction.jpg"))
        metrics = model.val(data=str(Path(data).resolve()),split="test",imgsz=imgsz,batch=1,
                            device=0,plots=False,conf=0.001,iou=0.6,rect=False,
                            project=str(out/"validation"),name=name,exist_ok=True)
        report.append({"model":name,"size_mib":path.stat().st_size/1024**2,
                       "mean_ms":float(np.mean(times)),"median_ms":float(np.median(times)),
                       "p95_ms":float(np.percentile(times,95)),"fps":1000/float(np.mean(times)),
                       "mAP50":float(metrics.box.map50),"mAP50_95":float(metrics.box.map),
                       "precision":float(metrics.box.mp),"recall":float(metrics.box.mr)})
        del prediction,model,metrics
        torch.cuda.empty_cache()
    baseline = report[1]
    for row in report:
        row["mAP50_95_drop_vs_trt_fp32"] = baseline["mAP50_95"]-row["mAP50_95"]
        row["speedup_vs_trt_fp32"] = baseline["mean_ms"]/row["mean_ms"]
    with (out/"precision_comparison.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    (out/"precision_comparison.json").write_text(json.dumps({"environment":env,"warmup":warmup,
        "iterations":iterations,"test_images":len(images),"timing":"end-to-end predict including file read and NMS",
        "results":report},indent=2))
    return report

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["inspect","onnx","build","int8","compare","package"])
    p.add_argument("--weights",default="yolov8n.pt")
    p.add_argument("--out",type=Path,default=Path("runs/artefacts"))
    p.add_argument("--onnx",type=Path)
    p.add_argument("--data",type=Path)
    p.add_argument("--imgsz",type=int,default=640)
    p.add_argument("--workspace",type=float,default=2)
    p.add_argument("--iterations",type=int,default=50)
    p.add_argument("--warmup",type=int,default=5)
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    graph = a.onnx or a.out/"yolov8n.onnx"
    if a.stage=="inspect":
        report = {"checkpoint":checkpoint_info(a.weights),"inventory":inventory(Path("."))}
        if graph.exists():
            report["onnx"]=graph_info(graph)
        report["engines"]={}
        for path in sorted(a.out.glob("*.engine")):
            try:
                report["engines"][path.name]=inspect_engine(path)
            except (ImportError,RuntimeError) as exc:
                report["engines"][path.name]={"inspection_unavailable":str(exc)}
        (a.out/"artefact_inventory.json").write_text(json.dumps(report,indent=2,default=str))
    elif a.stage=="onnx":
        report=export_onnx(a.weights,a.out,a.imgsz)
    elif a.stage=="build":
        report=build_engines(graph,a.out,a.workspace,a.weights,a.imgsz)
    elif a.stage in ("int8","compare"):
        if a.data is None:
            p.error("--data is required")
        report=export_int8(a.weights,a.data,a.out,a.imgsz,a.workspace) if a.stage=="int8" else compare(a.weights,a.out,a.data,a.imgsz,a.iterations,a.warmup)
    else:
        archive=a.out/"visionport_artefacts.zip"
        with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
            for path in sorted(a.out.iterdir()):
                if path.is_file() and path.suffix.lower() in {".engine",".plan",".onnx",".json",".csv",".jpg"}:
                    z.write(path,path.name)
            if Path(a.weights).is_file():
                z.write(a.weights,Path(a.weights).name)
        report={"archive":str(archive)}
    print(json.dumps(report,indent=2,default=str))

if __name__=="__main__":
    main()
