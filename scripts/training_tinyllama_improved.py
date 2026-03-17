import os
import ssl

# Disable SSL verification
ssl._create_default_https_context = ssl._create_unverified_context
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''
os.environ['SSL_CERT_FILE'] = ''

# Monkey patch httpx
import httpx
_original_client_init = httpx.Client.__init__

def patched_client_init(self, *args, **kwargs):
    kwargs['verify'] = False
    kwargs.setdefault('timeout', 300.0)
    _original_client_init(self, *args, **kwargs)

httpx.Client.__init__ = patched_client_init

import time
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch

# -----------------------------
# Device (Mac M1)
# -----------------------------
device = "mps" if torch.backends.mps.is_available() else "cpu"
print("Using device:", device)

print("\n==============================")
print("🚀 Starting IMPROVED LoRA Training (TinyLlama)")
print("==============================\n")

start_time = time.time()

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# -----------------------------
# Load tokenizer
# -----------------------------
print("📦 Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
print("✅ Tokenizer loaded\n")

# -----------------------------
# Load dataset
# -----------------------------
print("📂 Loading dataset...")
dataset = load_dataset("json", data_files="../data/lora_training_dataset.jsonl")["train"]

# Split into train/validation
train_size = int(0.9 * len(dataset))
train_dataset = dataset.select(range(train_size))
eval_dataset = dataset.select(range(train_size, len(dataset)))

print(f"✅ Dataset loaded:")
print(f"   - Training samples: {len(train_dataset)}")
print(f"   - Validation samples: {len(eval_dataset)}\n")

# -----------------------------
# Improved tokenization
# -----------------------------
print("🔄 Tokenizing dataset...")

def format_prompt(example):
    prompt = f"""<|system|>
You are an AI assistant that analyzes production logs and generates incident summaries.
</s>
<|user|>
Analyze the following production logs and generate an incident summary.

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

# -----------------------------
# Load model
# -----------------------------
print("📦 Loading model...")

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.float32,
    low_cpu_mem_usage=True
)

# Prepare for training
model.config.use_cache = False
model.gradient_checkpointing_enable()
model = model.to(device)

print("✅ Model loaded\n")

# -----------------------------
# Apply LoRA with better config
# -----------------------------
print("⚙️ Applying LoRA...")

lora_config = LoraConfig(
    r=16,                      # Increased rank for better capacity
    lora_alpha=32,             # Scaling factor
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],  # More modules
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

print("✅ LoRA applied\n")

# -----------------------------
# Training configuration
# -----------------------------
batch_size = 2              # Increased batch size
grad_accum = 4
epochs = 5                  # More epochs
warmup_steps = 50

steps_per_epoch = len(train_dataset) // (batch_size * grad_accum)
total_steps = steps_per_epoch * epochs

print(f"📊 Training configuration:")
print(f"   - Batch size: {batch_size}")
print(f"   - Gradient accumulation: {grad_accum}")
print(f"   - Epochs: {epochs}")
print(f"   - Steps per epoch: {steps_per_epoch}")
print(f"   - Total steps: {total_steps}\n")

# -----------------------------
# Progress callback
# -----------------------------
class ProgressCallback(TrainerCallback):
    
    def on_epoch_begin(self, args, state, control, **kwargs):
        print(f"\n{'='*60}")
        print(f"🔄 Starting Epoch {int(state.epoch) + 1}/{epochs}")
        print(f"{'='*60}\n")

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % 10 == 0:
            step = state.global_step
            total = state.max_steps
            percent = (step / total) * 100
            
            print(f"📊 Step {step}/{total} ({percent:.1f}%)")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            if "loss" in logs:
                print(f"   📉 Train Loss: {logs['loss']:.4f}")
            if "eval_loss" in logs:
                print(f"   ✅ Eval Loss: {logs['eval_loss']:.4f}")

# -----------------------------
# Training arguments
# -----------------------------
training_args = TrainingArguments(
    output_dir="./lora-tinyllama-improved",
    per_device_train_batch_size=batch_size,
    per_device_eval_batch_size=batch_size,
    gradient_accumulation_steps=grad_accum,
    learning_rate=3e-4,                    # Higher learning rate
    num_train_epochs=epochs,
    warmup_steps=warmup_steps,
    logging_steps=10,
    eval_strategy="epoch",                 # Evaluate each epoch
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    weight_decay=0.01,
    lr_scheduler_type="cosine",            # Better scheduler
)

# -----------------------------
# Trainer
# -----------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    callbacks=[ProgressCallback()]
)

print("\n🔥 Training started...\n")

trainer.train()

# -----------------------------
# Save model
# -----------------------------
print("\n💾 Saving model...")
model.save_pretrained("tinyllama-log-lora-improved")
tokenizer.save_pretrained("tinyllama-log-lora-improved")

end_time = time.time()

print("\n==============================")
print("🎉 Training Completed")
print("==============================")
print(f"⏱ Total time: {(end_time - start_time)/60:.2f} minutes")
print(f"📁 Model saved to: tinyllama-log-lora-improved\n")