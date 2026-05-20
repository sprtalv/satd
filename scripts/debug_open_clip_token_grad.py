"""Debug the open_clip token-gradient computation graph on a single source-target pair."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from satd.open_clip_debug import run_open_clip_debug_entry


if __name__ == "__main__":
    run_open_clip_debug_entry()
