"""Run the classification proxy sanity-check pipeline."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from satd.evaluate_proxy import run_proxy_entry


if __name__ == "__main__":
    run_proxy_entry()
