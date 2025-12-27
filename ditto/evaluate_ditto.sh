set -euo pipefail

PYTHON_BIN="python3"
SCRIPT_PATH="evaluate_get_threshold.py"

MODEL_PT="trained_models/model_S2.pt"
LM="distilbert"

VAL_PATH="data/brand_year/val.txt"
TEST_PATH="data/brand_year/test.txt"

BATCH_SIZE=32
NUM_WORKERS=2
METRIC="f1"
STEP=0.01
OUT_MD="results/stats_s2.md"

echo "[INFO] Running evaluation..."
echo "  MODEL_PT=${MODEL_PT}"
echo "  LM=${LM}"
echo "  VAL_PATH=${VAL_PATH}"
echo "  TEST_PATH=${TEST_PATH}"
echo "  OUT_MD=${OUT_MD}"

$PYTHON_BIN "$SCRIPT_PATH" \
  --model_pt "$MODEL_PT" \
  --lm "$LM" \
  --validset "$VAL_PATH" \
  --testset "$TEST_PATH" \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  --metric "$METRIC" \
  --step "$STEP" \
  --out_md "$OUT_MD"

echo "[INFO] Done. Report written to: $OUT_MD"
