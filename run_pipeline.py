"""Run the whole project end to end:  python run_pipeline.py

  1. bronze   CFPB zips -> Parquet (every row, untouched)
  2. silver   bank complaints, cleaned and checked
  3. gold     8 SQL tables
  4. index    search index over the narratives  (add --dense for embeddings)
  5. eval     search quality report
  6. distill  teacher vs student classifier (about 10 minutes)
  7. game     held-out complaints for the app's triage game
  8. charts   README images

Skip the slow distillation step with --skip-distill.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

STEPS = [
    ("bronze", ["ingest_bronze.py"]),
    ("silver", ["transform_silver.py"]),
    ("gold", ["build_gold.py"]),
    ("index", ["-m", "rag.index"]),
    ("eval", ["-m", "rag.evaluate"]),
    ("distill", ["distill.py"]),
    ("game", ["make_game_set.py"]),
    ("charts", ["make_charts.py"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", action="store_true", help="also build embeddings (downloads a model)")
    ap.add_argument("--skip-distill", action="store_true")
    args = ap.parse_args()

    start = time.time()
    for name, cmd in STEPS:
        if name in ("distill", "game") and args.skip_distill:
            continue
        if name == "index" and args.dense:
            cmd = cmd + ["--dense"]
        print(f"\n== {name}")
        t = time.time()
        subprocess.run([sys.executable, *cmd], cwd=SRC, check=True)
        print(f"   done in {time.time() - t:.0f}s")
    print(f"\nPipeline finished in {(time.time() - start) / 60:.1f} minutes. "
          "Start the app with:  streamlit run app.py")


if __name__ == "__main__":
    main()
