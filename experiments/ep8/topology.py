"""Build an isolated NCCL source tree or check an EP8 transport log."""

import argparse
import hashlib
import re
import shutil
import tempfile
from pathlib import Path

BUILD_ID = "pairlab-2273-v1"
TAG = "v2.27.3-1"
NCCL_SHA = "97cde99265d0b76004b96e258deea6365df18ff9a292b8588f648e59c3ce1f2e"
SOURCE_HASHES = {
    "src/graph/paths.cc": "84ec6467dbb5a8ded8e984c5b3a58541a061590ec2e66aaff07b225901b4b4e0",
    "src/transport.cc": "cc798a175c80a780ebde176f9acdf786648dec35b1cd0717fdc1e9e75602b1a2",
}
POLICY_HEADER = r"""
#ifndef NCCL_PAIRLAB_POLICY_H_
#define NCCL_PAIRLAB_POLICY_H_
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <limits.h>
#include <string>
#include <vector>

struct PairlabEntry { uint64_t bus; int group; };
struct PairlabConfig {
  bool active;
  bool valid;
  std::vector<PairlabEntry> entries;
  PairlabConfig() : active(false), valid(true) {
    const char* enable = getenv("NCCL_PAIRLAB_ENABLE");
    if (!enable || strcmp(enable, "0") == 0) return;
    if (strcmp(enable, "1") != 0) { active = true; valid = false; return; }
    active = true;
    const char* map = getenv("NCCL_PAIRLAB_BUS_GROUPS");
    if (!map || !*map) { valid = false; return; }
    std::string text(map);
    size_t pos = 0;
    while (pos < text.size()) {
      size_t end = text.find(',', pos);
      if (end == std::string::npos) end = text.size();
      std::string item = text.substr(pos, end-pos);
      size_t eq = item.find('=');
      if (eq == std::string::npos || eq == 0 || eq+1 == item.size()) { valid = false; return; }
      std::string left = item.substr(0, eq), right = item.substr(eq+1);
      if (left.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos ||
          right.find_first_not_of("0123456789") != std::string::npos) { valid = false; return; }
      char* tail = NULL;
      errno = 0;
      unsigned long long bus = strtoull(left.c_str(), &tail, 16);
      if (errno || !tail || *tail || bus > 0x00ffffffffffffffULL) { valid = false; return; }
      errno = 0;
      long group = strtol(right.c_str(), &tail, 10);
      if (errno || !tail || *tail || group < 0 || group > INT_MAX) { valid = false; return; }
      for (size_t i=0; i<entries.size(); ++i) {
        if (entries[i].bus == bus) { valid = false; return; }
      }
      PairlabEntry entry = {static_cast<uint64_t>(bus), static_cast<int>(group)};
      entries.push_back(entry);
      if (end == text.size()) break;
      pos = end+1;
      if (pos == text.size()) { valid = false; return; }
    }
    if (entries.empty()) valid = false;
  }
};
inline const PairlabConfig& pairlabConfig() {
  static const PairlabConfig config;
  return config;
}
// 1: allow P2P; 0: require SHM; -1: malformed map or unknown GPU, fail closed.
inline int pairlabAllow(uint64_t first, uint64_t second) {
  const PairlabConfig& c = pairlabConfig();
  if (!c.active) return 1;
  if (!c.valid) return -1;
  int a=-1, b=-1;
  for (size_t i=0; i<c.entries.size(); ++i) {
    if (c.entries[i].bus == first) a = c.entries[i].group;
    if (c.entries[i].bus == second) b = c.entries[i].group;
  }
  if (a < 0 || b < 0) return -1;
  return a == b ? 1 : 0;
}
#endif
"""

TOPO_INSERT = r"""
  // Pairlab: stable PCI bus IDs, not communicator ranks or CUDA ordinal assumptions.
  int pairlabAllowed = pairlabAllow(
      static_cast<uint64_t>(NCCL_TOPO_ID_LOCAL_ID(gpu1->id)),
      static_cast<uint64_t>(NCCL_TOPO_ID_LOCAL_ID(system->nodes[GPU].nodes[g2].id)));
  if (pairlabAllowed < 0) {
    WARN("PAIRLAB invalid/missing GPU bus-ID mapping in NCCL_PAIRLAB_BUS_GROUPS");
    return ncclInvalidArgument;
  }
  if (!pairlabAllowed) return ncclSuccess; // outputs already initialized to no P2P.

"""

TRANSPORT_INSERT = r"""
  const bool pairlabActive = pairlabConfig().active;
  int pairlabAllowed = pairlabAllow(static_cast<uint64_t>(myInfo->busId),
                                   static_cast<uint64_t>(peerInfo->busId));
  if (pairlabAllowed < 0) {
    WARN("PAIRLAB invalid/missing GPU bus-ID mapping in transport selection");
    return ncclInvalidArgument;
  }
  const int pairlabWanted = pairlabAllowed ? TRANSPORT_P2P : TRANSPORT_SHM;
"""

ROUTE_INSERT = r"""
      if (type == 1) {
        INFO(NCCL_INIT,
             "PAIRLAB_ROUTE world=%d src=%d dst=%d srcbus=%llx dstbus=%llx kind=%s restricted=%d channel=%d conn=%d",
             comm->nRanks, myInfo->rank, peerInfo->rank,
             static_cast<unsigned long long>(myInfo->busId),
             static_cast<unsigned long long>(peerInfo->busId),
             transport->name, pairlabActive ? 1 : 0, channelId, connIndex);
      }
"""


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(
            "Pinned NCCL source patch anchor is missing/ambiguous: " + repr(old[:100])
        )
    return text.replace(old, new, 1)


def patch_source(root):
    root = Path(root)
    for rel, expected in SOURCE_HASHES.items():
        if sha(root / rel) != expected:
            raise RuntimeError(f"Unexpected source hash for {rel}; refusing a blind patch.")
    (root / "src/include/pairlab_policy.h").write_text(POLICY_HEADER)
    p = root / "src/graph/paths.cc"
    text = p.read_text()
    text = replace_once(text, '#include "core.h"', '#include "pairlab_policy.h"\n#include "core.h"')
    text = replace_once(
        text, "  int intermediateIndex = -1;\n", TOPO_INSERT + "  int intermediateIndex = -1;\n"
    )
    text += (
        '\nextern "C" __attribute__((visibility("default"))) const char* ncclPairlabBuildId() { return "'
        + BUILD_ID
        + '"; }\n'
    )
    text += 'extern "C" __attribute__((visibility("default"))) int ncclPairlabActive() { return pairlabConfig().active ? 1 : 0; }\n'
    p.write_text(text)
    p = root / "src/transport.cc"
    text = p.read_text()
    text = replace_once(text, '#include "comm.h"', '#include "pairlab_policy.h"\n#include "comm.h"')
    text = replace_once(
        text,
        "  for (int t=0; t<NTRANSPORTS; t++) {",
        TRANSPORT_INSERT + "\n  for (int t=0; t<NTRANSPORTS; t++) {\n"
        "    if (pairlabActive && t != pairlabWanted) continue;",
    )
    anchor = "      if (transportType) *transportType = t;"
    text = replace_once(text, anchor, ROUTE_INSERT + anchor)
    p.write_text(text)


ROUTE_RE = re.compile(
    r"PAIRLAB_ROUTE world=(\d+) src=(\d+) dst=(\d+) srcbus=([0-9a-f]+) "
    r"dstbus=([0-9a-f]+) kind=(\S+) restricted=(\d+) channel=(\d+) conn=(\d+)"
)


def audit_routes(texts, cfg, probe_data):
    world = len(cfg["gpus"])
    group_of = {g: k for k, group in enumerate(cfg["groups"]) for g in group}
    restricted = cfg["mode"] == "restricted"
    buses = {i: probe_data["devices"][g]["nccl_bus_hex"] for i, g in enumerate(cfg["gpus"])}
    expected = {
        (s, d): (
            "SHM" if restricted and group_of[cfg["gpus"][s]] != group_of[cfg["gpus"][d]] else "P2P"
        )
        for s in range(world)
        for d in range(world)
        if s != d
    }
    found, errors = {}, []
    for text in texts:
        for m in ROUTE_RE.finditer(text):
            n, s, d, a, b, kind, enabled, channel, conn = m.groups()
            s, d = int(s), int(d)
            if int(n) != world or s == d:
                continue
            if (s, d) not in expected:
                errors.append(f"Invalid rank in route {s}->{d}")
                continue
            found.setdefault((s, d), set()).add(kind)
            if (
                int(enabled) != int(restricted)
                or int(a, 16) != int(buses[s], 16)
                or int(b, 16) != int(buses[d], 16)
            ):
                errors.append(f"Wrong GPU mapping/policy in route {s}->{d}")
    edges = []
    for pair, want in expected.items():
        observed = sorted(found.get(pair, set()))
        ok = observed == [want]
        if not ok:
            errors.append(f"{pair[0]}->{pair[1]} expected={want}, observed={observed}")
        edges.append(
            {
                "src_rank": pair[0],
                "dst_rank": pair[1],
                "expected": want,
                "observed": observed,
                "passed": ok,
            }
        )
    return {
        "passed": not errors,
        "world_size": world,
        "verified_edges": sum(e["passed"] for e in edges),
        "expected_p2p_edges": sum(v == "P2P" for v in expected.values()),
        "expected_shm_edges": sum(v == "SHM" for v in expected.values()),
        "errors": errors,
        "edges": edges,
    }


def prepare(src, destination):
    """Leave the input tree alone. Publish a copy only after all anchors match."""
    src, destination = src.resolve(strict=True), destination.resolve()
    if destination.exists() or destination.is_relative_to(src):
        raise ValueError("Choose an unused destination outside the source tree")
    for path in src.rglob("*"):
        if path.is_symlink():
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to(src) or not resolved.is_file():
                raise ValueError("Only internal file links are supported")
    with tempfile.TemporaryDirectory(dir=destination.parent) as stage:
        candidate = Path(stage) / "nccl"
        shutil.copytree(src, candidate, ignore=shutil.ignore_patterns(".git", "build"))
        patch_source(candidate)
        candidate.rename(destination)


def check(text, topology, buses):
    if len(buses) != 8 or len(set(int(bus, 16) for bus in buses)) != 8:
        raise ValueError("Expected eight different hexadecimal NCCL PCI bus IDs in rank order")
    cfg = dict(
        gpus=list(range(8)),
        groups=[[2 * i, 2 * i + 1] for i in range(4)],
        mode="restricted" if topology == "H2" else "baseline",
    )
    result = audit_routes([text], cfg, dict(devices=[{"nccl_bus_hex": b} for b in buses]))
    if not result["passed"]:
        raise ValueError("\n".join(result["errors"]))
    return result["verified_edges"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    copy = actions.add_parser("prepare")
    copy.add_argument("source", type=Path)
    copy.add_argument("destination", type=Path)
    verify = actions.add_parser("check")
    verify.add_argument("topology", choices=["H1", "H2"])
    verify.add_argument("log", type=Path)
    verify.add_argument("buses", nargs=8, help="NCCL bus IDs in rank order, as hexadecimal digits")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.source, args.destination)
        print("Prepared", TAG, BUILD_ID)
    else:
        print("Verified directed edges", check(args.log.read_text(), args.topology, args.buses))
