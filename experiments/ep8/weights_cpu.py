import os, json, hashlib
from pathlib import Path

OUT = Path(__file__).resolve().parent
MODEL = Path(os.environ["HEXA_MODEL_PATH"])
HREV = "59d61f3ce65a6d9863b86d2e96597125219dc754"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_text())


import struct, torch
import torch.nn.functional as F
from functools import lru_cache

BASE = "model.language_model."
BF = torch.bfloat16


@lru_cache(None)
def index():
    lock = read(OUT / "configs/model_lock.json")
    assert (
        lock["revision"] == HREV
        and sha(MODEL / "model.safetensors.index.json")
        == lock["files"]["model.safetensors.index.json"]
    )
    return read(MODEL / "model.safetensors.index.json")["weight_map"]


@lru_cache(None)
def head(f):
    with (MODEL / f).open("rb") as stream:
        n = struct.unpack("<Q", stream.read(8))[0]
        return json.loads(stream.read(n)), 8 + n


def tensor(name):
    f = index()[name]
    header, offset = head(f)
    spec = header[name]
    dtype = {"BF16": BF, "F32": torch.float32, "F16": torch.float16}[spec["dtype"]]
    a, b = spec["data_offsets"]
    data = bytearray(b - a)
    with (MODEL / f).open("rb") as stream:
        stream.seek(offset + a)
        if stream.readinto(data) != b - a:
            raise EOFError(f"Truncated tensor {name}")
    return torch.frombuffer(data, dtype=dtype).view(*spec["shape"])
