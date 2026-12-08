"""Freeze a new game-level test cohort from the pinned Tenhou stream."""
import json
from pathlib import Path

from datasets import load_dataset


def main():
    root = Path(__file__).resolve().parent / "data"
    reference = [json.loads(line) for line in (root / "tenhou_sample_100.jsonl").read_text(encoding="utf-8-sig").splitlines()]
    known = {game["game_id"] for game in reference}
    dataset = load_dataset(
        "hhim8826/tenhou-houou-mjai",
        revision="f9a5a0dca2ce4a09d73749582694803c96b04b04",
        split="train",
        streaming=True,
        cache_dir=str(root.parent / ".hf_cache"),
    )
    games = []
    for game in dataset:
        if game["game_id"] in known:
            continue
        known.add(game["game_id"])
        games.append(game)
        if len(games) == 40:
            break
    if len(games) != 40:
        raise RuntimeError("Could not freeze 40 additional unique games")
    (root / "holdout_games.jsonl").write_text(
        "".join(json.dumps(game, ensure_ascii=False) + "\n" for game in games), encoding="utf-8"
    )
    (root / "holdout_splits.json").write_text(
        json.dumps({game["game_id"]: "test" for game in games}, indent=2), encoding="utf-8"
    )
    print("Frozen 40 new game IDs, disjoint from all 100 original games.")


if __name__ == "__main__":
    main()
