"""Generate paper tables and result macros from the saved experiment outputs."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "final_results"
NAMES = {"rule": "Tile efficiency rule", "midterm": "Midterm MLP", "efficiency": "Efficiency features",
         "weighted": "Weighted loss", "history": "Ordered history"}
CLASSES = {
    "discard": "Discard", "pass": "Pass", "pon": "Pon", "chi": "Chi", "riichi_discard": "Riichi + discard",
    "ron": "Ron", "tsumo": "Tsumo", "ankan": "Ankan", "kakan": "Kakan", "abortive_draw": "Abortive draw",
    "daiminkan": "Daiminkan",
}
CONTEXT = {"self_draw": "Own draw", "response_to_discard": "Discard response", "after_call": "After own call"}
ACCURACY = "exact_action_accuracy"
F1 = "macro_f1_fixed_11_types"


def load(path):
    return json.loads((ROOT / path).read_text())


def pct(value):
    return f"{100 * value:.2f}\\%"


def row(*cells):
    return " & ".join(map(str, cells)) + r" \\"


def table(columns, header, rows, caption, label):
    return "\n".join([r"\begin{table}[t]", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
                      r"\centering\small", rf"\begin{{tabular}}{{{columns}}}", r"\toprule", row(*header),
                      r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def main():
    report = Path(sys.argv[1])
    report.mkdir(parents=True, exist_ok=True)
    old = load("action_dataset/data/statistics.json")
    holdout = load("action_dataset/holdout/statistics.json")
    midterm = load("mlp_results/comparison.json")
    dev = load("final_results/development.json")
    test = load("final_results/holdout.json")
    chosen = dev["selected"]
    assert chosen == test["selected"]
    models = test["models"]
    rule, control, final = (models[n] for n in ("rule", "midterm", chosen))
    paired = test["paired"]["midterm"]
    lo, hi = paired["descriptive_95pct_game_bootstrap_delta"]
    macros = dict(FinalName=NAMES[chosen], FinalAcc=pct(final[ACCURACY]), MidtermAcc=pct(control[ACCURACY]),
                  RuleAcc=pct(rule[ACCURACY]), FinalDev=pct(dev["models"][chosen]["metrics"][ACCURACY]),
                  FinalFone=f"{final[F1]:.4f}", MidtermFone=f"{control[F1]:.4f}",
                  FinalDelta=f"{100 * paired['paired_accuracy_delta']:+.2f}",
                  RuleDelta=f"{100 * test['paired']['rule']['paired_accuracy_delta']:+.2f}",
                  DeltaLow=f"{100 * lo:+.2f}", DeltaHigh=f"{100 * hi:+.2f}",
                  FinalOnly=f"{paired['mlp_only_correct']:,}", MidtermOnly=f"{paired['baseline_only_correct']:,}",
                  RandomAcc=pct(rule["uniform_random_expected_exact_accuracy"]))
    (report / "metrics.tex").write_text("".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in macros.items()))

    splits = [(old, name) for name in ("train", "dev", "test")] + [(holdout, "test")]
    data, header = [], ("Label", "Train", "Dev", "Pilot", "Final")
    data.append(row("Games", *(s["split_games"][f] for s, f in splits)))
    for key, label in CLASSES.items():
        data.append(row(label, *(f"{s['label_types'][f].get(key, 0):,}" for s, f in splits)))
    data.append(row("Total", *(f"{s['split_samples'][f]:,}" for s, f in splits)))
    (report / "data_table.tex").write_text(table("lrrrr", header, data, "Game and action counts by split. Pilot denotes the midterm test.", "tab:data"))

    tuning = [row(f"Midterm {run['config']['hidden']}", run["config"]["lr"], run["best"]["epoch"],
                  pct(run["best"]["dev_accuracy"])) for run in midterm["runs"]]
    for name in ("efficiency", "weighted", "history"):
        entry = dev["models"][name]
        tuning.append(row(NAMES[name], "0.001", entry["epoch"], pct(entry["metrics"][ACCURACY])))
    (report / "development_table.tex").write_text(table("lrrr", ("Model", "LR", "Epoch", "Exact"),
        tuning, "Development checkpoint selection. Epoch is the first epoch reaching the best exact accuracy.", "tab:dev"))

    results = [row(NAMES[name], pct(m[ACCURACY]), pct(m["action_type_accuracy"]), f"{m[F1]:.4f}")
               for name, m in models.items()]
    (report / "test_table.tex").write_text(table("lrrr", ("Model", "Exact", "Type", "Macro-F1"),
        results, "Performance on 23,881 decisions from 40 new games.", "tab:test"))

    breakdown = []
    for key, name in CONTEXT.items():
        values = [m["by_decision_type"][key] for m in (rule, control, final)]
        breakdown.append(row(name, f"{values[0]['samples']:,}", *(pct(v[ACCURACY]) for v in values)))
    values = [m["opponent_riichi"] for m in (rule, control, final)]
    breakdown.append(row("Opponent riichi", f"{values[0]['samples']:,}", *(pct(v[ACCURACY]) for v in values)))
    (report / "context_table.tex").write_text(table("lrrrr", ("Context", "Count", "Rule", "MLP", "Final"),
        breakdown, "Exact accuracy by decision context. Opponent riichi overlaps the other rows.", "tab:context"))

    rows = []
    for key in ("pass", "chi", "pon", "riichi_discard", "ron", "tsumo"):
        a, b = (m["per_action_type"][key] for m in (control, final))
        rows.append(row(CLASSES[key], f"{b['support']:,}", f"{a['precision']:.2f}/{a['recall']:.2f}",
                        f"{b['precision']:.2f}/{b['recall']:.2f}"))
    (report / "call_table.tex").write_text(table("lrrr", ("Type", "Count", "MLP P/R", "Final P/R"),
        rows, "Selected action-type precision (P) and recall (R) on the final test.", "tab:calls"))


if __name__ == "__main__":
    main()
