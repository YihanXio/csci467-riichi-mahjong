"""Restore the two raw cohorts in their recorded order from Hugging Face."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))

from datasets import load_dataset


def main():
    manifest = json.loads((DATA / "source_manifest.json").read_text())
    needed = {game for ids in manifest.values() for game in ids}
    found = {}
    stream = load_dataset("hhim8826/tenhou-houou-mjai",
                          revision="f9a5a0dca2ce4a09d73749582694803c96b04b04",
                          split="train", streaming=True)
    for game in stream:
        identifier = game["game_id"]
        if identifier in needed:
            found[identifier] = game
            needed.remove(identifier)
            if not needed:
                break
    if needed:
        raise RuntimeError(f"{len(needed)} recorded games are missing")
    for name, ids in manifest.items():
        (DATA / name).write_text("".join(json.dumps(found[i], ensure_ascii=False) + "\n" for i in ids),
                                 encoding="utf-8")
    print(f"Restored {len(found)} source games.")


if __name__ == "__main__":
    main()
