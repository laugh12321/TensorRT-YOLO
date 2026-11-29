"""Download and verify the fixed weights and input images.

Sources:
  - yolo11n.pt: Ultralytics assets, v8.3.0 release (AGPL-3.0)
  - bus.jpg / zidane.jpg: Ultralytics sample images (AGPL-3.0)
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

from common import IMAGES_DIR, WEIGHTS_DIR, sha256

ASSETS = [
    (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
        WEIGHTS_DIR / "yolo11n.pt",
        "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    ),
    (
        "https://ultralytics.com/images/bus.jpg",
        IMAGES_DIR / "bus.jpg",
        "c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63",
    ),
    (
        "https://ultralytics.com/images/zidane.jpg",
        IMAGES_DIR / "zidane.jpg",
        "16d73869e3267a7d4ed00de8e860833bd1657c1b252e94c0c348277adc7b6edb",
    ),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    for url, dest, expected in ASSETS:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and not args.force:
            actual = sha256(dest)
            if actual != expected:
                raise SystemExit(f"hash mismatch for existing {dest}: {actual} != {expected}")
            print(f"ok {dest} {actual}")
            continue
        print(f"downloading {url}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        actual = sha256(tmp)
        if actual != expected:
            tmp.unlink()
            raise SystemExit(f"hash mismatch for {url}: {actual} != {expected}")
        tmp.replace(dest)
        print(f"ok {dest} {actual}")


if __name__ == "__main__":
    sys.exit(main())
