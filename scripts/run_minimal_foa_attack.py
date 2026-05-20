"""Run FOA-aligned SATD attack and save adversarial images plus metadata."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from satd.attacks import run_foa_attack_entry


if __name__ == "__main__":
    run_foa_attack_entry()
