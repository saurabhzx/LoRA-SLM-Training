import os
import ssl

# Disable SSL verification (temporary fix)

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
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, TrainerCallback
from peft import LoraConfig, get_peft_model
import torch




print("\n==============================")
print("🚀 Starting LoRA Training")
print("==============================\n")

start_time = time.time()

model_name = "mistralai/Mistral-7B-v0.1"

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
dataset = load_dataset("json", data_files="../data/lora_training_dataset.jsonl")
dataset = dataset["train"]
print(f"✅ Dataset loaded with {len(dataset)} samples\n")

# -----------------------------
# Tokenization
# -----------------------------
print("🔄 Tokenizing dataset...")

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
        max_length=512   # reduced for safety
    )

    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

dataset = dataset.map(format_prompt)

print("✅ Tokenization complete\n")

# -----------------------------
# Load model
# -----------------------------
print("📦 Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)
print("✅ Model loaded\n")

# -----------------------------
# Apply LoRA
# -----------------------------
print("⚙️ Applying LoRA...")
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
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
grad_accum = 4
epochs = 3

steps_per_epoch = len(dataset) // (batch_size * grad_accum)
total_steps = steps_per_epoch * epochs

print(f"📊 Steps per epoch: {steps_per_epoch}")
print(f"📊 Total training steps: {total_steps}\n")

# -----------------------------
# Custom progress callback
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
            f"{remaining} steps remaining"
        )

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            print(f"📉 Loss: {logs['loss']:.4f}")

# -----------------------------
# Training arguments
# -----------------------------
training_args = TrainingArguments(
    output_dir="./lora-mistral-logs",
    per_device_train_batch_size=batch_size,
    gradient_accumulation_steps=grad_accum,
    learning_rate=2e-4,
    num_train_epochs=epochs,
    logging_steps=10,
    save_strategy="epoch",
    fp16=True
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
model.save_pretrained("mistral-log-lora")
tokenizer.save_pretrained("mistral-log-lora")

end_time = time.time()

print("\n==============================")
print("🎉 Training Completed")
print("==============================")
print(f"⏱ Total time: {(end_time - start_time)/60:.2f} minutes\n")