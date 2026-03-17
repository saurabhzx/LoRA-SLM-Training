
import os
import ssl
import time
from datasets import load_dataset
import torch

# SSL fixes (same as before)
ssl._create_default_https_context = ssl._create_unverified_context
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''
os.environ['SSL_CERT_FILE'] = ''

import httpx
_original_client_init = httpx.Client.__init__

def patched_client_init(self, *args, **kwargs):
    kwargs['verify'] = False
    kwargs.setdefault('timeout', 300.0)
    _original_client_init(self, *args, **kwargs)

httpx.Client.__init__ = patched_client_init

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model

device = "mps" if torch.backends.mps.is_available() else "cpu"
print("Using device:", device)

print("\n==============================")
print("🚀 Training with CLEAN Data")
print("==============================\n")

start_time = time.time()
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# Load tokenizer
print("📦 Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

# ✅ Load CLEAN dataset
print("📂 Loading CLEAN dataset...")
dataset = load_dataset("json", data_files="../data/lora_training_dataset_clean.jsonl")["train"]

train_size = int(0.9 * len(dataset))
train_dataset = dataset.select(range(train_size))
eval_dataset = dataset.select(range(train_size, len(dataset)))

print(f"✅ Clean dataset loaded:")
print(f"   - Training: {len(train_dataset)}")
print(f"   - Validation: {len(eval_dataset)}\n")

# Tokenization
print("🔄 Tokenizing...")

def format_prompt(example):
    prompt = f"""<|system|>
You are an AI assistant that analyzes production ERROR logs and generates incident summaries.
</s>
<|user|>
Analyze the following ERROR logs and create a concise incident summary.

Logs:
{example['input']}
</s>
<|assistant|>
{example['output']}
</s>"""

    tokens = tokenizer(
        prompt,
        truncation=True,
        padding="max_length",
        max_length=512
    )
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

train_dataset = train_dataset.map(format_prompt, remove_columns=train_dataset.column_names)
eval_dataset = eval_dataset.map(format_prompt, remove_columns=eval_dataset.column_names)

print("✅ Tokenization complete\n")

# Load model
print("📦 Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.float32,
    low_cpu_mem_usage=True
)

model.config.use_cache = False
model.gradient_checkpointing_enable()
model = model.to(device)

# Apply LoRA
print("⚙️ Applying LoRA...")
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Training config
batch_size = 2
grad_accum = 4
epochs = 10  # More epochs for clean data

print(f"\n📊 Training config:")
print(f"   - Epochs: {epochs}")
print(f"   - Batch size: {batch_size}")
print(f"   - Grad accum: {grad_accum}\n")

class ProgressCallback(TrainerCallback):
    def on_epoch_begin(self, args, state, control, **kwargs):
        print(f"\n{'='*60}")
        print(f"🔄 Epoch {int(state.epoch) + 1}/{epochs}")
        print(f"{'='*60}\n")

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % 10 == 0:
            print(f"📊 Step {state.global_step}/{state.max_steps}")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            if "loss" in logs:
                print(f"   📉 Loss: {logs['loss']:.4f}")
            if "eval_loss" in logs:
                print(f"   ✅ Eval: {logs['eval_loss']:.4f}")

training_args = TrainingArguments(
    output_dir="./lora-tinyllama-clean",
    per_device_train_batch_size=batch_size,
    per_device_eval_batch_size=batch_size,
    gradient_accumulation_steps=grad_accum,
    learning_rate=3e-4,
    num_train_epochs=epochs,
    warmup_steps=50,
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    weight_decay=0.01,
    lr_scheduler_type="cosine",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    callbacks=[ProgressCallback()]
)

print("\n🔥 Training started...\n")
trainer.train()

print("\n💾 Saving model...")
model.save_pretrained("tinyllama-log-lora-clean")
tokenizer.save_pretrained("tinyllama-log-lora-clean")

end_time = time.time()
print(f"\n⏱ Total time: {(end_time - start_time)/60:.2f} minutes")
print(f"📁 Model: tinyllama-log-lora-clean\n")