from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model = "Qwen/Qwen2.5-0.5B-Instruct"

print("Loading base model...")
model = AutoModelForCausalLM.from_pretrained(base_model)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(base_model)

print("Loading adapters...")
model = PeftModel.from_pretrained(model, "./adapters")

print("Merging model...")
merged_model = model.merge_and_unload()

print("Saving merged model...")
merged_model.save_pretrained("./merged-model")
tokenizer.save_pretrained("./merged-model")

print("DONE")
