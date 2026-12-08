# Learning Legal Actions in Riichi Mahjong

Yihan Xiong, CSCI 467 final project. The final evaluation uses 40 additional Tenhou games and the 80/10 training/development split from the midterm. The 10 original pilot test games remain separate. The release includes the exact game IDs and ordering, code to restore and extract the data, saved checkpoints, and metrics.

Source dataset: [hhim8826/tenhou-houou-mjai](https://huggingface.co/datasets/hhim8826/tenhou-houou-mjai/tree/f9a5a0dca2ce4a09d73749582694803c96b04b04). The sharing archive uses a manifest and a regeneration script in place of republishing the underlying logs. The project's local copy retains the exact raw and derived files. See the dataset card for the original source terms.

## Reproduce results

Run from the project root with Python 3.10. The experiments used PyTorch 1.13.1+cpu, NumPy 1.23.4, datasets 5.1.0, `mjai` 0.2.1 for extraction, and `mahjong` 1.4.0 for the heuristic and added features. Install the two Mahjong dependencies in separate environments or isolate the baseline package with the target directory below. The original extractor imports only the compiled `mjai` engine.

```text
python -m pip install torch==1.13.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.23.4 datasets==5.1.0 huggingface_hub==2.4.0
python -m pip install --no-deps mjai==0.2.1
python -m pip install --target .baseline_deps mahjong==1.4.0

python restore_source_data.py
python action_dataset/extract_actions.py --input data/tenhou_sample_100.jsonl --splits action_dataset/game_splits.json --out action_dataset/data
python action_dataset/extract_actions.py --input data/holdout_games.jsonl --splits data/holdout_splits.json --out action_dataset/holdout
python action_dataset/validate_dataset.py --input data/tenhou_sample_100.jsonl --data action_dataset/data
python action_dataset/validate_dataset.py --input data/holdout_games.jsonl --splits data/holdout_splits.json --data action_dataset/holdout
python -m unittest test_mlp test_action_baseline

python demo.py --split dev --limit 0 --show 0
python train_mlp.py
python final_experiments.py train
python final_experiments.py test
python final_audit.py
python final_tables.py report_tables
```

The saved midterm checkpoint in `mlp_results/best_mlp.pt` is the comparator used in the report. Skip `train_mlp.py` to compare against that exact checkpoint. The package also includes the frozen refinement checkpoints. To score the packaged checkpoints without fitting again, skip `final_experiments.py train` after reconstructing the datasets. The first training run builds a large local tensor cache and can take several minutes on CPU. Seeds and checkpoint selections are saved in the result files. Minor numerical differences can arise across PyTorch builds and hardware.

`final_results/development.json` records model selection. `final_results/holdout.json` records all evaluation metrics. Run the test stage to regenerate row-level predictions, and then run the audit stage to recreate the 50 sampled mismatches. The accompanying review gives the manual interpretation. The final command writes the LaTeX tables and metrics macros to `report_tables/`.
