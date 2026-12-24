"""Build rank groups for qwen3_moe_instruct."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from group_solver import build_groups


if __name__ == "__main__":
    build_groups(experts=128, layers=48, default_ep=16)
