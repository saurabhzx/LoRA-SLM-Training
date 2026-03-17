import os
import ssl

# Disable SSL (temporary)
ssl._create_default_https_context = ssl._create_unverified_context
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''
os.environ['SSL_CERT_FILE'] = ''

import time
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model
import torch

# -----------------------------
# Device setup (Mac M1)
# -----------------------------
device = "mps" if torch.backends.mps.is_available() else "cpu"
print("Using device:", device)

print("\n==============================")
print("🚀 Starting LoRA Training (Phi-3 Mini)")
print("==============================\n")

start_time = time.time()

# ✅ Lightweight model
model_name = "microsoft/Phi-3-mini-4k-instruct"

# -----------------------------
# Load tokenizer
# -----------------------------
print("📦 Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
print("✅ Tokenizer loaded\n")

# -----------------------------
# Load dataset
# -----------------------------
print("📂 Loading dataset...")
dataset = load_dataset("json", data_files="../data/lora_training_dataset.jsonl")["train"]
print(f"✅ Dataset loaded with {len(dataset)} samples\n")

# -----------------------------
# Tokenization
# -----------------------------
print("🔄 Tokenizing dataset...")

max_seq_length = 512

def format_prompt(example):
    prompt = f"""
### Instruction:
{example['instruction']}

### Logs:
{example['input']}

### Response:
{example['output']}
"""

    tokens = tokenizer(
        prompt,
        truncation=True,
        padding="max_length",
        max_length=max_seq_length
    )

    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

dataset = dataset.map(format_prompt)

print("✅ Tokenization complete\n")

# -----------------------------
# Load model (Mac safe config)
# -----------------------------
print("📦 Loading model...")

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.float32,              # safer for M1
    low_cpu_mem_usage=True
)

model.config.use_cache = False
model.gradient_checkpointing_enable()

model = model.to(device)

print("✅ Model loaded\n")

# -----------------------------
# Apply LoRA
# -----------------------------
print("⚙️ Applying LoRA...")

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)

print("✅ LoRA applied\n")

# -----------------------------
# Training steps calculation
# -----------------------------
batch_size = 1
grad_accum = 2
epochs = 2

steps_per_epoch = len(dataset) // (batch_size * grad_accum)
total_steps = steps_per_epoch * epochs

print(f"📊 Steps per epoch: {steps_per_epoch}")
print(f"📊 Total training steps: {total_steps}\n")

# -----------------------------
# Progress callback
# -----------------------------
class ProgressCallback(TrainerCallback):

    def on_step_end(self, args, state, control, **kwargs):
        step = state.global_step
        total = state.max_steps

        percent = (step / total) * 100
        remaining = total - step

        print(
            f"📊 Step {step}/{total} | "
            f"{percent:.2f}% done | "
            f"{remaining} remaining"
        )

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            print(f"📉 Loss: {logs['loss']:.4f}")

# -----------------------------
# Training arguments
# -----------------------------
training_args = TrainingArguments(
    output_dir="./lora-phi3-logs",
    per_device_train_batch_size=batch_size,
    gradient_accumulation_steps=grad_accum,
    learning_rate=2e-4,
    num_train_epochs=epochs,
    logging_steps=5,
    save_strategy="epoch",
)

# -----------------------------
# Trainer
# -----------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    callbacks=[ProgressCallback()]
)

print("\n🔥 Training started...\n")

trainer.train()

# -----------------------------
# Save model
# -----------------------------
print("\n💾 Saving model...")
model.save_pretrained("phi3-log-lora")
tokenizer.save_pretrained("phi3-log-lora")

end_time = time.time()

print("\n==============================")
print("🎉 Training Completed")
print("==============================")
print(f"⏱ Total time: {(end_time - start_time)/60:.2f} minutes\n")