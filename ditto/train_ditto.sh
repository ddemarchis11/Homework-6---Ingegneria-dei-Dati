OUTPUT_PATH="results_ditto/brand_year"

python train_ditto.py \
  --task car_comparison_data_S2 \
  --batch_size 32 \
  --run_id 12 \
  --logdir "${OUTPUT_PATH}log" \
  --lm distilbert \
  --finetuning \
  --lr 3e-5 \
  --n_epochs 5 \
  --save_model \
  --device cuda