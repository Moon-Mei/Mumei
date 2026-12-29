# ---------------------------------------------------------------------------
# ADAPTER Mumei dùng khi chat (chat.py, app.py, eval, python -m mem extract)
# Đổi dòng này để chọn adapter. Muốn thử 1 lần thì dùng --adapter <thư mục> thay vì sửa ở đây.
#   C:\Mumei\adapters\ALL                                  (adapter cũ, trước khi train memory)
#   C:\Mumei\adapters\mem_v1\adapter_final                 (train memory, epoch 3)
#   C:\Mumei\adapters\mem_v1\epochs\checkpoint-211 / -422  (epoch 1 / epoch 2)
# ---------------------------------------------------------------------------
FINAL_ADAPTER_DIR = r"C:\Mumei\adapters\Main"

# Model
MODEL_NAME = "Qwen/Qwen3-4B"
MAX_SEQ_LENGTH = 1024
USE_4BIT = True

# Data
RAW_DATA_DIR = r"C:\Mumei\data\raw"
PROCESSED_DATA_PATH = r"C:\Mumei\Mumei\datagen\out\mumei_mem_v1.jsonl"   # made by datagen/
VAL_SPLIT = 0.025
TRAINING_MODE = "chat"

# Training on this PC (training/train.py). Colab writes its own config.py and ignores this part.
TRAIN_ADAPTER_DIR = r"C:\Mumei\adapters\local_train"      # a local run never overwrites the adapter above
OUTPUT_DIR = r"C:\Mumei\adapters\local_train\checkpoints"
NUM_EPOCHS = 2
PER_DEVICE_BATCH_SIZE = 1
GRAD_ACCUMULATION_STEPS = 8
LEARNING_RATE = 2e-4
WARMUP_RATIO = 0.03
LOGGING_STEPS = 10
SAVE_STEPS = 100
EVAL_STEPS = 100

# LoRA / QLoRA
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = None
