import json
from pathlib import Path
from datasets import load_dataset


output_dir = Path(__file__).resolve().parent / "data"
output_dir.mkdir(parents=True, exist_ok=True)
output_file = output_dir / "tenhou_sample_100.jsonl"

ds = load_dataset(
    "hhim8826/tenhou-houou-mjai",
    split="train",
    streaming=True,
)


with output_file.open("w", encoding="utf-8") as f:
    for count, game in enumerate(ds.take(100), start=1):
        f.write(json.dumps(game, ensure_ascii=False) + "\n")
        f.flush()
        print(f"saved {count}/100 ")

print(f"Saved：{output_file}")