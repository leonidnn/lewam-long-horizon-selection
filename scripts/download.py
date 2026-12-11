"""Download a LeWAM checkpoint and dataset from Hugging Face into $STABLEWM_HOME (layout expected by lewam's eval).

  python scripts/download.py --task puzzle            # checkpoint + dataset (compressed 30 GB, 84 GB unpacked)
  python scripts/download.py --task puzzle --no_data  # checkpoint only (enough for scripts/collect_puzzle_heldout.py)
Datasets are .h5.zst archives; they are unpacked with `zstd -d --long=27` (as in lewam's README).
"""
import argparse, os, subprocess
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

DATA = {"puzzle": "puzzle_expert", "scene": "scene_expert", "pusht": "pusht"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(DATA), required=True)
    ap.add_argument("--no_data", action="store_true")
    a = ap.parse_args()
    home = Path(os.environ["STABLEWM_HOME"])
    snapshot_download(f"LeWAM/lewam-{a.task}", local_dir=home / "checkpoints" / f"lewam-{a.task}")
    if a.no_data:
        return
    ds = home / "datasets"; ds.mkdir(parents=True, exist_ok=True)
    name = DATA[a.task]
    if not (ds / f"{name}.h5").exists():
        z = hf_hub_download(f"LeWAM/lewam-{a.task}", f"{name}.h5.zst", repo_type="dataset", local_dir=ds)
        subprocess.run(["zstd", "-d", "--long=27", z, "-o", str(ds / f"{name}.h5")], check=True)
    print("ready:", home / "checkpoints" / f"lewam-{a.task}", ds / f"{name}.h5")


if __name__ == "__main__":
    main()
