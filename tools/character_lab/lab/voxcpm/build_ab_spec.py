"""Build a blind A/B listening spec from an evaluation scorecard and sweep report.

Set VOICE_LAB_CHARACTER and configure the character's listening_ab section.
The script supplies the lines, including held-out lines with original recordings.
Each pairing uses the best take per line and system by the sweep's delivery score.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sweep_report import DEFAULT_RATE_LIMITS, character, delivery_parts, rate_limits  # noqa: E402


def take_score(t: dict, rates: tuple[float, float] = DEFAULT_RATE_LIMITS) -> float:
    parts = delivery_parts(t, rates)
    deliv = st.fmean(parts.values()) if parts else 0.5
    sel = t.get("selection_score")
    if sel is None:
        sel = (t.get("composite") or 0.0) - (0.0 if t.get("gate_pass") else 1.0)
    return 0.8 * sel + 0.2 * deliv


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scorecard", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261007)
    args = p.parse_args()
    config = character.load()
    lab = config["lab"]
    settings = config.get("listening_ab", {})
    rates = rate_limits(config)
    card = json.loads(args.scorecard.read_text(encoding="utf-8"))
    report = json.loads(args.report.read_text(encoding="utf-8"))
    ranked = [r["adapter"] for r in report["adapter_ranking"] if "lora_v2" in r["adapter"]]
    if len(ranked) < 2:
        p.error("the sweep report must rank at least two LoRA v2 adapters")
    top1, top2 = ranked[:2]
    script_path = lab / settings.get("script", "delivery/takes_script.json")
    script = json.loads(script_path.read_text(encoding="utf-8"))
    lines = {ln["id"]: ln for ln in script["lines"]}
    corpus = {}
    for row in (lab / "corpus.jsonl").read_text(encoding="utf-8").splitlines():
        if row.strip():
            r = json.loads(row)
            corpus[r["id"]] = r
    best: dict[tuple[str, str], dict] = {}
    for t in card["takes"]:
        if t.get("unscored") or t.get("composite") is None or t.get("tier") == "leak":
            continue
        adapter = t["run_label"].split("/", 1)[-1].rsplit("--", 1)[0]
        key = (adapter, t["line_id"])
        s = take_score(t, rates)
        if key not in best or s > best[key]["_score"]:
            run_dir = lab / "takes" / t["run_label"]
            wav = Path(t["wav"]) if Path(t["wav"]).is_absolute() else run_dir / t["wav"]
            best[key] = {"_score": s, "take": t["take_id"], "wav": str(wav), "tier": t.get("tier"),
                         "composite": t.get("composite"), "wer": t.get("wer"), "similarity": t.get("similarity")}

    def side(adapter: str, line_id: str) -> dict:
        b = best[(adapter, line_id)]
        return {"label": f"{adapter} | {b['take']}", "wav": b["wav"], "score": round(b["_score"], 4),
                "tier": b["tier"], "composite": b["composite"], "wer": b["wer"], "identity": b["similarity"]}

    pairs = []
    prefix = settings.get("new_line_prefix", "")
    new_lines = [lid for lid, line in lines.items() if not line.get("heldout_id") and lid.startswith(prefix)]
    baseline = settings.get("baseline_adapter")
    comparisons = [(top2, "checkpoint #1 vs #2")]
    if baseline:
        comparisons.append((baseline, settings.get("baseline_comparison", "LoRA v2 #1 vs baseline adapter")))
    for comparator, tag in comparisons:
        for lid in new_lines:
            ln = lines[lid]
            pairs.append({"line_id": lid, "text": ln["text"], "delivery": ln["delivery"],
                          "script_id": ln.get("script_id"), "comparison": tag,
                          "x": side(top1, lid), "y": side(comparator, lid)})
    heldout = settings.get("heldout_lines", [lid for lid, line in lines.items() if line.get("heldout_id")])
    for lid in heldout:
        ln = lines[lid]
        pairs.append({"line_id": lid, "text": ln["text"], "delivery": ln["delivery"],
                      "script_id": f"held-out {ln['heldout_id']}", "comparison": "checkpoint #1 vs #2 (held-out)",
                      "x": side(top1, lid), "y": side(top2, lid), "original": corpus[ln["heldout_id"]]["audio"]})
    systems = {"#1": top1, "#2": top2}
    if baseline:
        systems[settings.get("baseline_system_key", "baseline")] = baseline
    spec = {"title": settings.get("title") or f"{config['display_name']} blind A/B",
            "character_name": config["display_name"], "seed": args.seed, "systems": systems,
            "ranking": report["adapter_ranking"], "pairs": pairs}
    for key in ("instructions", "storage_key", "heading"):
        if key in settings:
            spec[key] = settings[key]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(spec, indent=1), encoding="utf-8")
    print(f"{len(pairs)} pairs from {systems} -> {args.out}")


if __name__ == "__main__":
    main()
