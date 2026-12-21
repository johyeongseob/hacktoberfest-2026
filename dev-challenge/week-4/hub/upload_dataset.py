"""Upload the 300 scripted episodes to the Hugging Face Hub and check the copy.

The repository is created private. The card is hub/dataset_card.md; its frame
count and the table of the ten human demos are filled in here. After the
upload every remote file is compared with the local one by its checksum.

Usage (on the pod, from dev-challenge/week-4, after `hf auth login`):
    python hub/upload_dataset.py --repo HF_USER/libero-object-picnic-pairs \
        --root /workspace/outputs/week4/pairs30/scripted-chains \
        --originals /workspace/outputs/week4/train-data/pairs30-originals
"""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi


def checksum(path: Path, lfs: bool) -> str:
    # Large files are listed with their SHA-256, small ones with their git blob hash.
    digest = hashlib.sha256() if lfs else hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--originals", type=Path, required=True, help="prepare_data.py's copy of the human demos")
    args = parser.parse_args()

    info = json.loads((args.root / "meta/info.json").read_text())
    assert info["total_episodes"] == 300, info["total_episodes"]
    originals = [json.loads(line) for line in open(args.originals / "episodes.jsonl")]
    assert len(originals) == 10
    scene_of = {item: scene for scene, item in enumerate(
        ["alphabet soup", "cream cheese", "salad dressing", "bbq sauce", "ketchup",
         "tomato sauce", "butter", "milk", "chocolate pudding", "orange juice"])}
    originals.sort(key=lambda e: scene_of[e["items"][0]])
    table = "\n".join(f"| {scene_of[e['items'][0]]} | {e['items'][0]} | {e['source_episode']} |" for e in originals)
    card = (Path(__file__).parent / "dataset_card.md").read_text(encoding="utf-8")
    assert "{FRAMES}" in card and "{ORIGINALS}" in card
    card = card.replace("{FRAMES}", f"{info['total_frames']:,}").replace("{ORIGINALS}", table)
    (args.root / "README.md").write_text(card, encoding="utf-8")

    api = HfApi()
    print("account:", api.whoami()["name"], flush=True)
    api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(repo_id=args.repo, repo_type="dataset", folder_path=args.root, ignore_patterns=["images/**"],
                      commit_message="Add the 300 scripted episodes with their simulator states")
    version = info["codebase_version"]  # LeRobot looks for a tag with this name
    if version not in [t.name for t in api.list_repo_refs(args.repo, repo_type="dataset").tags]:
        api.create_tag(args.repo, tag=version, repo_type="dataset")

    remote = {f.path: f for f in api.list_repo_tree(args.repo, repo_type="dataset", recursive=True) if hasattr(f, "size")}
    local = [p for p in args.root.rglob("*") if p.is_file() and p.relative_to(args.root).parts[0] not in ("images", ".cache")]
    for path in local:
        name = path.relative_to(args.root).as_posix()
        assert name in remote, f"missing on the Hub: {name}"
        f = remote[name]
        expected = f.lfs.sha256 if f.lfs else f.blob_id
        assert checksum(path, bool(f.lfs)) == expected, f"differs on the Hub: {name}"
    size = sum(p.stat().st_size for p in local) / 1e9
    private = api.repo_info(args.repo, repo_type="dataset").private
    print(f"{len(local)} files, {size:.2f} GB, all match; private: {private}")
    print(f"https://huggingface.co/datasets/{args.repo}")
    print("UPLOAD_OK")


if __name__ == "__main__":
    main()
