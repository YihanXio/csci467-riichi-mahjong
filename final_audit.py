"""Create a fixed random sample of exact-action errors for manual review."""
import csv
import json
import random
from pathlib import Path

from final_experiments import DISCARDS, read_samples
from action_baseline import improving_types, shanten, tile_id

ROOT = Path(__file__).resolve().parent


def discard_measure(state, action):
    if action["type"] not in DISCARDS:
        return None
    counts = [0] * 34
    for tile in state["hand"]:
        counts[tile_id(tile)] += 1
    unseen = [4 - h - v for h, v in zip(counts, state["public_counts_34"])]
    counts[tile_id(action["tile"])] -= 1
    after = tuple(counts)
    has_meld = bool(state["melds"][0])
    return [shanten(after, has_meld), sum(unseen[t] for t in improving_types(after, has_meld))]


def main():
    out = ROOT / "final_results"
    name = json.loads((out / "holdout.json").read_text())["selected"]
    with (out / f"holdout_{name}.csv").open(newline="", encoding="utf-8") as file:
        errors = [row for row in csv.DictReader(file) if row["exact_correct"] == "0"]
    chosen = random.Random(20261207).sample(errors, 50)
    lookup = {row["sample_id"]: i for i, row in enumerate(chosen)}
    audit = [None] * len(chosen)
    for sample in read_samples(ROOT / "action_dataset/holdout/test.jsonl.gz"):
        index = lookup.get(sample["sample_id"])
        if index is None:
            continue
        observed = sample["y"]
        predicted = json.loads(chosen[index]["pred_action"])
        state = sample["x"]
        audit[index] = dict(case=index + 1, id=sample["sample_id"], context=sample["decision_type"],
                            hand=state["hand"], melds=state["melds"][0], actual=observed, predicted=predicted,
                            actual_efficiency=discard_measure(state, observed),
                            predicted_efficiency=discard_measure(state, predicted),
                            opponent_riichi=any(state["riichi_declared"][1:]),
                            trigger=state["trigger"], evidence=sample["label_evidence"],
                            rivers=state["discards"], riichi=state["riichi_declared"], winds=[state["round_wind"], state["seat_wind"]],
                            dora_indicators=state["dora_indicators"], scores=state["scores"])
    assert all(audit)
    result = dict(model=name, population=len(errors), seed=20261207, cases=audit)
    (out / "error_sample.json").write_text(json.dumps(result, indent=2))
    for case in audit:
        print({k: v for k, v in case.items() if k not in ("id", "rivers", "riichi", "scores")})


if __name__ == "__main__":
    main()
