"""
Standalone XAI runner — generates HiResCAM + Attention Rollout overlays for
three random validation images using the fold-1 checkpoints already on disk.

Skips training entirely; assumes
  ./checkpoints/efficientnetv2s_fold1.pth
  ./checkpoints/convnext_tiny_fold1.pth
  ./checkpoints/dinov2_fold1.pth
are present. Outputs land in ./outputs/xai/.

Usage:
    python run_xai.py              # pick 3 random images
    python run_xai.py path1 path2  # explicit image paths
"""

import random
import sys
from pathlib import Path

from experiment_run import (
    CFG, SEED, HandPDDataset, _run_xai_visualisation,
)


def main(argv):
    if len(argv) > 1:
        sample_paths = argv[1:]
    else:
        random.seed(SEED)
        ds = HandPDDataset(CFG["data_root"], transform=None)
        idxs = random.sample(range(len(ds)), 3)
        sample_paths = [ds.samples[i][0] for i in idxs]

    print(f"Running XAI on {len(sample_paths)} images:")
    for p in sample_paths:
        print(f"  - {p}")

    _run_xai_visualisation(sample_paths)
    print("\nDone. Overlays saved under ./outputs/xai/")


if __name__ == "__main__":
    main(sys.argv)
