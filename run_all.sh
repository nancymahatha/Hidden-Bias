#!/usr/bin/env bash
# Run the full face-verification pipeline and print every stage's output.
#
# Usage (from anywhere):
#   bash run_all.sh
#
# Each stage prints its own summary to the terminal; the CSV/PNG/NPZ outputs
# are written into results/ and metadata/.

set -e

cd "$(dirname "$0")"

PY=./.torchenv/Scripts/python.exe
MODELS="arcface adaface edgeface"

line() { printf '%s\n' "================================================================"; }

line
echo " Face verification pipeline"
echo " Project : $(pwd)"
echo " Python  : $PY"
line

for model in $MODELS; do
  echo ""
  echo ">>>>>>>>>>>>>>>>>> $model : embeddings <<<<<<<<<<<<<<<<<<"
  "$PY" src/extract_embeddings.py --model "$model"

  echo ""
  echo ">>>>>>>>>>>>>>>>>> $model : pair scoring <<<<<<<<<<<<<<<<"
  "$PY" src/score_pairs.py --model "$model"

  echo ""
  echo ">>>>>>>>>>>>>>>>>> $model : evaluation <<<<<<<<<<<<<<<<<<"
  "$PY" src/evaluate_model.py --model "$model"

  echo ""
  echo ">>>>>>>>>>>>>>>>>> $model : bootstrap CI <<<<<<<<<<<<<<<<"
  "$PY" src/bootstrap_ci.py --model "$model" --n-boot 2000
done

echo ""
echo ">>>>>>>>>>>>>>>>>> occlusion sensitivity <<<<<<<<<<<<<<<<<<"
"$PY" src/occlusion_sensitivity.py --models $MODELS

echo ""
line
echo " Done. Outputs written to results/ and metadata/."
line
