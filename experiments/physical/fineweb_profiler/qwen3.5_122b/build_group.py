"""Build rank groups for qwen3.5_122b."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from group_solver import build_groups


if __name__ == "__main__":
    build_groups(experts=256, layers=48, default_ep=32)
