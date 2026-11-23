"""Uniform runners for the PyTorch reference, LiteRT (.tflite) and ONNX Runtime graphs.

Every runner takes and returns numpy arrays in the wrapper's input and output order, so the drift
loop never needs to know which runtime it is talking to.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch


class TorchRunner:
    def __init__(self, module: torch.nn.Module, threads: int | None = None, name: str = "torch"):
        self.m = module.eval()
        self.threads = threads
        self.name = name

    def __call__(self, *args: np.ndarray) -> list[np.ndarray]:
        prev = torch.get_num_threads()
        if self.threads:
            torch.set_num_threads(self.threads)
        try:
            with torch.no_grad():
                out = self.m(*[torch.from_numpy(np.ascontiguousarray(a)) for a in args])
        finally:
            torch.set_num_threads(prev)
        out = out if isinstance(out, (tuple, list)) else (out,)
        return [o.numpy() for o in out]


def _out_key(name: str) -> int:
    m = re.search(r"(\d+)$", name)
    return int(m.group(1)) if m else 0


def quantize(x: np.ndarray, dtype, scale: float, zp: int) -> np.ndarray:
    """Float -> integer tensor with the model's (scale, zero point); round half to even like TFLite."""
    info = np.iinfo(dtype)
    q = np.rint(np.asarray(x, np.float64) / scale) + zp
    return np.clip(q, info.min, info.max).astype(dtype)


def dequantize(q: np.ndarray, scale: float, zp: int) -> np.ndarray:
    return ((np.asarray(q, np.float64) - zp) * scale).astype(np.float32)


def io_spec(path: str | Path) -> dict:
    """Input and output dtype, shape and quantization of a .tflite in signature order (what the app reads)."""
    r = TfliteRunner(path, 1)
    ind, outd = r.run.get_input_details(), r.run.get_output_details()

    def one(name, d):
        s, z = d["quantization"]
        return {"name": name, "dtype": np.dtype(d["dtype"]).name, "shape": [int(v) for v in d["shape"]],
                "scale": float(s), "zero_point": int(z)}

    return {"inputs": [one(k, ind[k]) for k in r.inputs], "outputs": [one(k, outd[k]) for k in r.outputs]}


class TfliteRunner:
    """ai_edge_litert Interpreter through the model's single signature (XNNPACK on CPU).

    Static INT8 exports have integer inputs and outputs (int16 for w8a16, int8 for w8a8). Float
    arguments are quantized with the input's scale and zero point and quantized outputs are
    dequantized, so callers always see float, exactly what the app does on the phone.
    """

    def __init__(self, path: str | Path, threads: int = 8):
        from ai_edge_litert.interpreter import Interpreter

        self.path = Path(path)
        self.name = self.path.stem
        self.it = Interpreter(model_path=str(path), num_threads=threads)
        sigs = self.it.get_signature_list()
        self.key = next(iter(sigs))
        self.inputs = list(sigs[self.key]["inputs"])
        self.outputs = sorted(sigs[self.key]["outputs"], key=_out_key)
        self.run = self.it.get_signature_runner(self.key)
        ind = self.run.get_input_details()
        outd = self.run.get_output_details()
        self.in_dtype = {k: ind[k]["dtype"] for k in self.inputs}
        self.in_q = {k: ind[k]["quantization"] for k in self.inputs}
        self.out_q = {k: outd[k]["quantization"] for k in self.outputs}

    def prepare(self, *args: np.ndarray) -> dict:
        feed = {}
        for k, a in zip(self.inputs, args):
            dt = self.in_dtype[k]
            s, z = self.in_q[k]
            a = np.ascontiguousarray(a)
            if np.issubdtype(dt, np.integer) and s > 0 and np.issubdtype(a.dtype, np.floating):
                feed[k] = quantize(a, dt, s, z)
            else:
                feed[k] = a.astype(dt, copy=False)
        return feed

    def finish(self, out: dict) -> list[np.ndarray]:
        res = []
        for k in self.outputs:
            v = np.asarray(out[k])
            s, z = self.out_q[k]
            res.append(dequantize(v, s, z) if np.issubdtype(v.dtype, np.integer) and s > 0 else v)
        return res

    def __call__(self, *args: np.ndarray) -> list[np.ndarray]:
        return self.finish(self.run(**self.prepare(*args)))


class OrtRunner:
    def __init__(self, path: str | Path, threads: int = 8):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.inputs = [i.name for i in self.s.get_inputs()]
        self.types = {i.name: i.type for i in self.s.get_inputs()}
        self.name = Path(path).stem + "_ort"

    def __call__(self, *args: np.ndarray) -> list[np.ndarray]:
        feed = {}
        for k, a in zip(self.inputs, args):
            dt = np.int32 if "int32" in self.types[k] else np.int64 if "int64" in self.types[k] else np.float32
            feed[k] = np.ascontiguousarray(a).astype(dt, copy=False)
        return self.s.run(None, feed)
