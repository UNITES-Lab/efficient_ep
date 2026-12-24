"""Generate a patched baseline file in a new location. Check the output against the archive."""

import argparse
from pathlib import Path
from hashlib import sha256

EXPECTED = {
    "occult": "15115715d3aa82215dd3d2720d7c5df403704197bc4c094b31bff355d7284c0a",
    "tutel": "d2a499e3399b111005d5bce94f437bb4ebc55c2229b2cdc58392de4d1b5027c9",
}


def patched(name, source):
    if name == "occult":
        a = source.index("    case torch::kFloat16:")
        b = source.index("    case torch::kBFloat16:", a)
        branch = (
            source[a:b].replace("kFloat16", "kFloat32").replace("<half*>", "<float*>")
        )
        result = source[:b] + branch + source[b:]
    else:
        result = source.replace(
            "(indices1_s[i] * capacity", "((long long)indices1_s[i] * capacity"
        )
        result = result.replace(
            "int indice = indices1_s[index]",
            "long long indice = (long long)indices1_s[index]",
        )
    if sha256(result.encode()).hexdigest() != EXPECTED[name]:
        raise ValueError(
            "Source does not produce the pinned modified file. Check the upstream version."
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", choices=list(EXPECTED))
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = patched(a.baseline, a.input.read_text())
    with a.output.open("x") as f:
        f.write(result)
