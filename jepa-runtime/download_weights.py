"""Fetch VL-JEPA weights into ``jepa-runtime/vljepa/weights/`` (needs ~3.5 GB free).

    python download_weights.py                # open-vljepa + embeddinggemma
    python download_weights.py --include-vjepa2  # also the frozen V-JEPA2 ViT-L

Layout produced::

    weights/open-vljepa.pt      cun-bjy/open-vljepa best.pt          (~2.1 GB)
    weights/vjepa2/             facebook/vjepa2-vitl-fpc64-256        (~1.3 GB)
    weights/embeddinggemma/     copied from runs/jepa-language/embeddinggemma-http
"""
import argparse
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "vljepa" / "weights"
LOCAL_EMBEDDING = HERE.parent / "runs" / "jepa-language" / "embeddinggemma-http"


def download(repo, filename, target_dir):
    from huggingface_hub import hf_hub_download
    target_dir.mkdir(parents=True, exist_ok=True)
    path = Path(hf_hub_download(repo, filename, local_dir=str(target_dir)))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-vjepa2", action="store_true",
                        help="also fetch facebook/vjepa2-vitl-fpc64-256 (~1.3 GB)")
    args = parser.parse_args()

    WEIGHTS.mkdir(parents=True, exist_ok=True)

    checkpoint = WEIGHTS / "open-vljepa.pt"
    if not checkpoint.is_file():
        print("downloading cun-bjy/open-vljepa best.pt (~2.1 GB)")
        path = download("cun-bjy/open-vljepa", "best.pt", WEIGHTS)
        path.replace(checkpoint)
    else:
        print("open-vljepa.pt already present")

    if args.include_vjepa2:
        target = WEIGHTS / "vjepa2"
        target.mkdir(parents=True, exist_ok=True)
        for name in ("config.json", "model.safetensors", "video_preprocessor_config.json"):
            if not (target / name).is_file():
                print(f"downloading facebook/vjepa2-vitl-fpc64-256 {name}")
                download("facebook/vjepa2-vitl-fpc64-256", name, target)

    if LOCAL_EMBEDDING.is_dir():
        target = WEIGHTS / "embeddinggemma"
        shutil.copytree(LOCAL_EMBEDDING, target, dirs_exist_ok=True)
        print("copied embeddinggemma snapshot from", LOCAL_EMBEDDING)
    else:
        print("WARNING: no local embeddinggemma snapshot at", LOCAL_EMBEDDING)

    print("done:", WEIGHTS)


if __name__ == "__main__":
    main()
