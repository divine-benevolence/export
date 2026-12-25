#!/usr/bin/env python3
"""Take the digit net through every route of the guide and record size, speed, difference and text. Writes assets/js/data.js.
Speeds are medians on one thread of a cloud server and only comparable with each other."""
import io, json, os, pathlib, re, subprocess, sys, tempfile, time, warnings
warnings.filterwarnings("ignore"); os.environ["OMP_NUM_THREADS"] = "1"
root = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(root / "code"))
import numpy as np, torch, net as N, onnx, onnxruntime as ort
torch.set_num_threads(1); tmp = pathlib.Path(tempfile.mkdtemp()); m = N.load(); x, y, xt, yt = N.digits(); one = xt[:1]; ref = m(xt).detach().numpy(); out = {"torch": torch.__version__.split("+")[0], "ort": ort.__version__}
def clock(f, n=400):
    for _ in range(30): f()
    t = []
    for _ in range(n): s = time.perf_counter(); f(); t.append(time.perf_counter() - s)
    return round(float(np.median(t) * 1e6), 1)
R = {}
def add(name, run, size, **k):
    o = np.concatenate([np.asarray(run(xt[i:i + 1])) for i in range(len(xt))]); R[name] = dict(us=clock(lambda: run(one)), kb=round(size / 1024, 1), acc=round(float((o.argmax(1) == yt.numpy()).mean()), 4), diff=float(np.abs(o - ref).max()), **k); print(name, R[name], flush=True)
with torch.inference_mode(): add("PyTorch, eager", lambda a: m(a), os.path.getsize(root / "code/digitnet.pt"))
cm = torch.compile(m)
with torch.inference_mode(): add("torch.compile", lambda a: cm(a), os.path.getsize(root / "code/digitnet.pt"))
torch.onnx.export(m, (xt[:2],), dynamic_shapes={"x": {0: "batch"}}, verbose=False).save(str(tmp / "d.onnx"))
def sess(f, lvl="ORT_ENABLE_ALL", save=None):
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.log_severity_level = 3; so.graph_optimization_level = getattr(ort.GraphOptimizationLevel, lvl)
    if save: so.optimized_model_filepath = str(save)
    return ort.InferenceSession(str(f), so, providers=["CPUExecutionProvider"])
s0 = sess(tmp / "d.onnx", "ORT_DISABLE_ALL"); add("ONNX Runtime, no optimization", lambda a: s0.run(None, {"x": a.numpy()})[0], os.path.getsize(tmp / "d.onnx"))
s1 = sess(tmp / "d.onnx", save=tmp / "o.onnx"); add("ONNX Runtime", lambda a: s1.run(None, {"x": a.numpy()})[0], os.path.getsize(tmp / "d.onnx"))
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType
class Reader(CalibrationDataReader):
    def __init__(s): s.i = iter([{"x": x[k:k + 32].numpy()} for k in range(0, 320, 32)])
    def get_next(s): return next(s.i, None)
quantize_static(str(tmp / "d.onnx"), str(tmp / "q.onnx"), Reader(), quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)
s2 = sess(tmp / "q.onnx", save=tmp / "qo.onnx"); add("ONNX Runtime, int8", lambda a: s2.run(None, {"x": a.numpy()})[0], os.path.getsize(tmp / "q.onnx"))
ops = lambda f: [n.op_type for n in onnx.load(str(f)).graph.node]
out["ops"] = {"onnx": ops(tmp / "d.onnx"), "opt": ops(tmp / "o.onnx"), "qdq": ops(tmp / "q.onnx"), "qopt": ops(tmp / "qo.onnx")}
try:
    import openvino as ov
    o = ov.convert_model(torch.export.export(m, (xt[:1],))); ov.save_model(o, str(tmp / "d.xml")); c = ov.Core().compile_model(o, "CPU", {"INFERENCE_NUM_THREADS": 1}); add("OpenVINO", lambda a: c(a.numpy())[0], os.path.getsize(tmp / "d.xml") + os.path.getsize(tmp / "d.bin"))
except Exception as e: print("openvino", e)
try:
    import litert_torch
    e = litert_torch.convert(m, (one,)); e.export(str(tmp / "d.tflite"))
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=str(tmp / "d.tflite"), num_threads=1); it.allocate_tensors(); i0, o0 = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    def lt(a): it.set_tensor(i0, a.numpy()); it.invoke(); return it.get_tensor(o0)
    add("LiteRT", lt, os.path.getsize(tmp / "d.tflite"))
except Exception as e: print("litert", e)
try:
    from executorch.exir import to_edge_transform_and_lower
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.runtime import Runtime
    ep = torch.export.export(m, (one,)); keep = []
    for name, part in (("ExecuTorch, portable kernels", None), ("ExecuTorch, XNNPACK", [XnnpackPartitioner()])):
        p = to_edge_transform_and_lower(ep, partitioner=part).to_executorch(); (tmp / "d.pte").write_bytes(p.buffer); prog = Runtime.get().load_program(p.buffer); me = prog.load_method("forward"); keep.append((prog, me, p))
        add(name, lambda a, me=me: me.execute([a])[0], len(p.buffer))
except Exception as e: print("executorch", repr(e)[:400])
out["runs"] = R
# the six floors of the home page
ep = torch.export.export(m, (xt[:2],)); body = lambda g: [re.sub(r"torch\.ops\.", "", re.sub(r";  .*", "", l)).strip() for l in g.graph_module.print_readable(print_output=False).splitlines() if "torch.ops" in l or "[0]" in l and "getitem" in l]
out["floors"] = {"aten": body(ep), "core": body(ep.run_decompositions())}
(root / "assets/js/data.js").write_text("/* Recorded by tools/make_data.py. */\nV.D = " + json.dumps(out, separators=(",", ":"), ensure_ascii=False) + ";\n"); print(json.dumps(out["ops"]), "\n", "\n".join(out["floors"]["core"]))
