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
echo ">>>>>>>>>>>>>>>>>> score normalisation (mitigation) <<<<<<<<"
for model in $MODELS; do
  "$PY" src/score_normalization.py --model "$model"
done

# Fairness analysis needs demographic labels. Skip it cleanly when the
# annotation sheet has not been merged yet, rather than failing the whole run.
echo ""
if [ -f metadata/participants.csv ]; then
  echo ">>>>>>>>>>>>>>>>>> fairness analysis <<<<<<<<<<<<<<<<<<<<<<"
  "$PY" src/fairness_analysis.py --all-models --all-attributes
else
  echo ">>>>>>>>>>>>>>>>>> fairness analysis: SKIPPED <<<<<<<<<<<<<<"
  echo "  metadata/participants.csv not found."
  echo "  Fill metadata/participants_annotation.xlsx, then run:"
  echo "    python src/merge_demographics.py --form metadata/participants_annotation.xlsx"
  echo "    python src/fairness_analysis.py --all-models --all-attributes"
fi

echo ""
echo ">>>>>>>>>>>>>>>>>> summary <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<"
"$PY" show_results.py

echo ""
echo ">>>>>>>>>>>>>>>>>> outputs guide <<<<<<<<<<<<<<<<<<<<<<<<<<<<"
"$PY" src/build_outputs_guide.py

echo ""
line
echo " Done. Outputs written to results/ and metadata/."
echo " Open OUTPUTS_GUIDE.html for a readable guide to every output."
line
