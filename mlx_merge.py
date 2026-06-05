from mlx_lm import load, generate
from mlx_lm.tuner.utils import load_adapters
from mlx_lm.utils import save_config
import mlx.core as mx
import os

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_PATH = "./adapters"
OUTPUT_PATH = "./merged-model"

print("Loading base model...")
model, tokenizer = load(BASE_MODEL)

print("Loading adapters...")
model = load_adapters(model, ADAPTER_PATH)

print("Saving merged model...")
os.makedirs(OUTPUT_PATH, exist_ok=True)

model.save_weights(f"{OUTPUT_PATH}/model.safetensors")

tokenizer.save_pretrained(OUTPUT_PATH)

save_config(model.config, f"{OUTPUT_PATH}/config.json")

print("DONE")
