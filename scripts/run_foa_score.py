"""Compute FOA-style keyword scores from generated captions."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from satd.foa_score import run_foa_score_entry


if __name__ == "__main__":
    run_foa_score_entry()
