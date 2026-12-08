"""Train and compare three single-component changes to the midterm action MLP."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from action_baseline import improving_types, select_action, shanten, tile_id
from demo import calculate_metrics
from mlp_model import ActionMLP, LABELS, encode
from train_mlp import compare, prediction_rows, prepare

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "final_results"
CACHE = ROOT / ".final_cache"
DISCARDS = {"discard", "riichi_discard"}
VARIANTS = ("efficiency", "weighted", "history")


def read_samples(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def efficiency_features(state, actions):
    hand = [0] * 34
    for tile in state["hand"]:
        hand[tile_id(tile)] += 1
    unseen = [4 - h - v for h, v in zip(hand, state["public_counts_34"])]
    assert min(unseen) >= 0
    has_meld = bool(state["melds"][0])
    options = {}
    for tile in {tile_id(a["tile"]) for a in actions if a["type"] in DISCARDS}:
        after = hand.copy()
        after[tile] -= 1
        counts = tuple(after)
        options[tile] = (counts, shanten(counts, has_meld))
    best = min((distance for _, distance in options.values()), default=None)
    best_ukeire = {
        tile: sum(unseen[k] for k in improving_types(counts, has_meld))
        for tile, (counts, distance) in options.items() if distance == best
    }
    result = np.zeros((len(actions), 4), dtype=np.float32)
    for index, action in enumerate(actions):
        if action["type"] in DISCARDS:
            tile = tile_id(action["tile"])
            result[index] = (
                1, options[tile][1] / 8, tile in best_ukeire, best_ukeire.get(tile, 0) / 136
            )
    return result


def history_features(state):
    events = [event for event in state["public_history"] if event["type"] == "dahai"]
    history = np.zeros((12, 43), dtype=np.float32)
    for slot, event in enumerate(reversed(events[-12:])):
        history[slot, LABELS.index(event["pai"])] = 1
        history[slot, 37 + event["actor"]] = 1
        history[slot, 41] = event.get("tsumogiri", False)
        history[slot, 42] = 1
    return history.ravel()


def augment(path, data):
    target = CACHE / (path.parent.name + "_" + path.stem + "_v1.pt")
    signature = (data["sha256"], hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if target.exists():
        saved = torch.load(target, map_location="cpu")
        if saved["signature"] == signature:
            return data | saved
    count, width = data["mask"].shape
    efficiency = np.zeros((count, width, 4), dtype=np.float32)
    history = np.zeros((count, 516), dtype=np.float32)
    opponent_riichi = np.zeros(count, dtype=bool)
    for index, sample in enumerate(read_samples(path)):
        assert sample["sample_id"] == data["meta"][index]["sample_id"]
        state, actions = sample["x"], sample["legal_actions"]
        efficiency[index, :len(actions)] = efficiency_features(state, actions)
        history[index] = history_features(state)
        opponent_riichi[index] = any(state["riichi_declared"][1:])
        if (index + 1) % 10000 == 0:
            print(f"{path.name}: augmented {index + 1}/{count}", flush=True)
    saved = dict(efficiency=torch.from_numpy(efficiency), history=torch.from_numpy(history),
                 opponent_riichi=opponent_riichi, signature=signature)
    torch.save(saved, target)
    return data | saved


def raw_features(path):
    states, features, labels, meta = [], [], [], []
    for sample in read_samples(path):
        state, actions = encode(sample["x"], sample["legal_actions"])
        states.append(state)
        features.append(actions)
        labels.append(sample["y_index"])
        meta.append({key: sample[key] for key in ("sample_id", "game_id", "decision_type", "y", "legal_actions")})
    width = max(map(len, features))
    actions = np.zeros((len(meta), width, 119), dtype=np.float32)
    mask = np.zeros((len(meta), width), dtype=bool)
    for i, candidates in enumerate(features):
        actions[i, :len(candidates)] = candidates
        mask[i, :len(candidates)] = True
    return dict(state=torch.from_numpy(np.stack(states)), actions=torch.from_numpy(actions),
                y=torch.tensor(labels), mask=torch.from_numpy(mask), meta=meta,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def batch(data, indices, variant):
    state = data["state"][indices]
    actions = data["actions"][indices]
    if variant == "history":
        # The recent-by-player block occupies indices 377..784.
        state = torch.cat([state[:, :377], data["history"][indices], state[:, 785:]], dim=1)
    if variant == "efficiency":
        actions = torch.cat([actions, data["efficiency"][indices]], dim=-1)
    return state, actions, data["mask"][indices]


@torch.no_grad()
def predict(model, data, variant):
    model.eval()
    return [
        index for start in range(0, len(data["y"]), 512)
        for index in model(*batch(data, slice(start, start + 512), variant)).argmax(1).tolist()
    ]


def summarize(data, indices):
    rows = prediction_rows(data, indices)
    metrics = calculate_metrics(rows)
    threatened = [r for r, flag in zip(rows, data["opponent_riichi"]) if flag]
    metrics["opponent_riichi"] = {
        "samples": len(threatened),
        "exact_action_accuracy": sum(r["exact_correct"] for r in threatened) / len(threatened) if threatened else None,
    }
    return metrics, rows


def save_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def midterm_model():
    checkpoint = torch.load(ROOT / "mlp_results/best_mlp.pt", map_location="cpu")
    model = ActionMLP(checkpoint["state_dim"], checkpoint["action_dim"], checkpoint["hidden"], checkpoint["dropout"])
    model.load_state_dict(checkpoint["state_dict"])
    return model


def fit(train, dev, variant):
    torch.manual_seed(42)
    state, actions, _ = batch(train, slice(0, 1), variant)
    model = ActionMLP(state.shape[1], actions.shape[2], 128, .1)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-4)
    frequency = Counter(m["y"]["type"] for m in train["meta"])
    weights = torch.tensor([frequency[m["y"]["type"]] ** (-.25 if variant == "weighted" else 0)
                            for m in train["meta"]], dtype=torch.float32)
    best, stale, history = -1, 0, []
    for epoch in range(1, 26):
        model.train()
        for ids in torch.randperm(len(train["y"])).split(256):
            optimizer.zero_grad(set_to_none=True)
            scores = model(*batch(train, ids, variant))
            losses = nn.functional.cross_entropy(scores, train["y"][ids], reduction="none")
            loss = (losses * weights[ids]).sum() / weights[ids].sum()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
        predictions = np.array(predict(model, dev, variant))
        accuracy = float(np.mean(predictions == dev["y"].numpy()))
        history.append(accuracy)
        print(f"{variant} epoch {epoch:2d}: {accuracy:.4%}", flush=True)
        if accuracy > best:
            best, stale = accuracy, 0
            torch.save({"state_dict": model.state_dict(), "state_dim": state.shape[1],
                        "action_dim": actions.shape[2], "epoch": epoch, "variant": variant},
                       RESULTS / f"{variant}.pt")
        else:
            stale += 1
            if stale == 5:
                break
    return history


def revised_model(variant):
    checkpoint = torch.load(RESULTS / f"{variant}.pt", map_location="cpu")
    model = ActionMLP(checkpoint["state_dim"], checkpoint["action_dim"], 128, .1)
    model.load_state_dict(checkpoint["state_dict"])
    return model, checkpoint["epoch"]


def train_models():
    data_folder = ROOT / "action_dataset/data"
    train = augment(data_folder / "train.jsonl.gz", prepare("train", CACHE))
    dev = augment(data_folder / "dev.jsonl.gz", prepare("dev", CACHE))
    summary = {"midterm": dict(metrics=summarize(dev, predict(midterm_model(), dev, "midterm"))[0], epoch=6)}
    for variant in VARIANTS:
        history = fit(train, dev, variant)
        model, epoch = revised_model(variant)
        metrics, rows = summarize(dev, predict(model, dev, variant))
        save_rows(RESULTS / f"dev_{variant}.csv", rows)
        summary[variant] = dict(metrics=metrics, epoch=epoch, history=history)
    selected = max(VARIANTS, key=lambda name: summary[name]["metrics"]["exact_action_accuracy"])
    (RESULTS / "development.json").write_text(json.dumps(dict(selected=selected, models=summary), indent=2))
    print("Development choice:", selected, flush=True)


def test_models():
    selection = json.loads((RESULTS / "development.json").read_text())["selected"]
    path = ROOT / "action_dataset/holdout/test.jsonl.gz"
    data = augment(path, raw_features(path))
    old_ids = set(json.loads((ROOT / "action_dataset/game_splits.json").read_text()))
    assert not old_ids & {sample["game_id"] for sample in data["meta"]}
    baseline = [select_action(sample["x"], sample["legal_actions"])[0] for sample in read_samples(path)]
    indices = {"rule": baseline, "midterm": predict(midterm_model(), data, "midterm")}
    for variant in VARIANTS:
        indices[variant] = predict(revised_model(variant)[0], data, variant)
    summary, predictions = {}, {}
    for name, chosen in indices.items():
        summary[name], predictions[name] = summarize(data, chosen)
        save_rows(RESULTS / f"holdout_{name}.csv", predictions[name])
        print(name, summary[name]["exact_action_accuracy"], flush=True)
    paired = {}
    for control in ("rule", "midterm"):
        comparison = compare(predictions[control], predictions[selection])
        paired[control] = {k: v for k, v in comparison.items() if k not in ("baseline", "mlp", "caution")}
    (RESULTS / "holdout.json").write_text(
        json.dumps(dict(selected=selection, models=summary, paired=paired, dataset_sha256=data["sha256"]), indent=2)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "test"])
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    random.seed(42)
    RESULTS.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    if args.stage == "train":
        train_models()
    else:
        test_models()


if __name__ == "__main__":
    main()
