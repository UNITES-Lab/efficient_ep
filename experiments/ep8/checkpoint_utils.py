from pathlib import Path
import json, hashlib, zipfile, numpy as np, torch, torch.distributed as dist

R = Path(__file__).resolve().parent


def restore_final(model, layout, seed, step=500):
    rank = dist.get_rank()
    dev = torch.device("cuda", rank)
    folder = R / "raw/sft/main" / f"{layout}_s{seed}" / f"checkpoint_{step:04d}"
    params = dict(model.named_parameters())
    verified = 0
    for source in [0] if rank == 0 else [0, rank]:
        meta = json.loads((folder / f"rank{source}_manifest.json").read_text())
        with zipfile.ZipFile(folder / f"rank{source}_weights_xor.zip") as z:
            for file, info in meta["parameters"].items():
                if source != rank and ".mlp.experts." in info["name"]:
                    continue
                delta = np.load(z.open(file), allow_pickle=False)
                if info.get("encoding") == "uint16_xor_byte_planes":
                    delta = (
                        delta[0].astype(np.uint16) | (delta[1].astype(np.uint16) << 8)
                    ).reshape(info["shape"])
                param = params[info["name"]]
                base = param.detach().cpu().view(torch.int16).numpy().view(np.uint16)
                new = np.bitwise_xor(base, delta).view(np.int16)
                assert hashlib.sha256(new.tobytes()).hexdigest() == info["reconstructed_sha256"]
                with torch.no_grad():
                    param.copy_(torch.from_numpy(new).view(torch.bfloat16).to(dev))
                verified += 1
    return verified
