"""Generate captions for stage-1 adversarial outputs."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from satd.blackbox_caption import run_blackbox_caption_entry


if __name__ == "__main__":
    run_blackbox_caption_entry()
