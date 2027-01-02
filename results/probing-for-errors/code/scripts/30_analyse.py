"""Run the frozen analysis (spec section 8): writes results.json and report.md."""
import argparse
import json
from pathlib import Path

from error_probes import analysis, report

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="directory with items.jsonl, features/, scores.jsonl, cv_hits.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=ROOT / "configs/analysis.json")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    results = analysis.run(a.input, cfg)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (out / "report.md").write_text(report.render(results), encoding="utf-8")
    if absent := [m for m, r in results["methods"].items() if r["absent"]]:
        print(f"WARNING: no scores for {', '.join(absent)}; the report lists them as absent")
    v = results["verdicts"]
    print(f"probe: {v['probe']['label']}; generalisation: {v['generalisation']['status']}; "
          f"correct value: {v['correct_value']['label']} -> {out}")


if __name__ == "__main__":
    main()
