set -euo pipefail

PYTHON_BIN="python3"
SCRIPT_PATH="timings_report.py"

MODEL_PT="trained_models/model_S1.pt"
LM="distilbert"

TEST_PATH="data/brand_fuel_transmission_year/train.txt"

BATCH_SIZE=32
NUM_WORKERS=2
STEP=0.01
OUT_MD="results/time_report_s1.md"

echo "[INFO] Running evaluation..."
echo "  MODEL_PT=${MODEL_PT}"
echo "  LM=${LM}"
echo "  TEST_PATH=${TEST_PATH}"
echo "  OUT_MD=${OUT_MD}"

$PYTHON_BIN "$SCRIPT_PATH" \
  --model_pt "$MODEL_PT" \
  --lm "$LM" \
  --testset "$TEST_PATH" \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  --step "$STEP" \
  --out_md "$OUT_MD"

echo "[INFO] Done. Report written to: $OUT_MD"
