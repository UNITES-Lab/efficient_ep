"""Build rank groups for olmoe_instruct."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from group_solver import build_groups


if __name__ == "__main__":
    build_groups(experts=64, layers=16, default_ep=8)
