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


class TfliteRunner:
    """ai_edge_litert Interpreter through the model's single signature (XNNPACK on CPU)."""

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
        details = self.run.get_input_details()
        self.in_dtype = {k: details[k]["dtype"] for k in self.inputs}

    def __call__(self, *args: np.ndarray) -> list[np.ndarray]:
        feed = {k: np.ascontiguousarray(a).astype(self.in_dtype[k], copy=False) for k, a in zip(self.inputs, args)}
        out = self.run(**feed)
        return [np.asarray(out[k]) for k in self.outputs]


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
