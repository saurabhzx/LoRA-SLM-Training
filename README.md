
# 🚀 LoRA-SLM Training — TinyLlama Log Analyzer

This project demonstrates how to fine‑tune **TinyLlama‑1.1B** using **LoRA** to analyze production logs and generate concise incident summaries. It includes scripts for synthetic log generation, LoRA model training, inference utilities, and troubleshooting notes for running everything on consumer hardware.

---

## 📘 Overview

This fine‑tuned model is capable of:

- Extracting **ERROR** and **WARN** log lines  
- Identifying affected **services**, **trace IDs**, and **timestamps**  
- Grouping related failures  
- Generating structured **incident summaries**  
- Providing actionable **DevOps recommendations**  
- Running efficiently on **CPU / Apple M1/M2 / small GPUs**

**Base Model:** TinyLlama/TinyLlama‑1.1B‑Chat‑v1.0  
**Training Method:** LoRA (Low‑Rank Adaptation)  
**Frameworks:** HuggingFace Transformers, PEFT, Accelerate  

---

# 🌟 Features

- Lightweight model (2.2GB base + ~10MB LoRA)  
- End‑to‑end training pipeline included  
- Synthetic dataset generator for logs  
- Fast inference on CPU (2–3 seconds)  
- Low GPU memory requirements (<8GB)  
- Easy to extend with custom log formats  

---

# 🧰 Prerequisites

- Python **3.8+**  
- RAM: **8GB+** (16GB recommended)  
- Optional GPU with **CUDA** or Apple **MPS**  
- Disk space: ~5GB  

---

# ⚙️ Installation

## 1️⃣ Clone Repository
```bash
git clone <your-repository-url>
cd llm-training
```

## 2️⃣ Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate          # macOS/Linux
venv\Scriptsctivate             # Windows
```

## 3️⃣ Install Requirements
`requirements.txt` contains:
```
torch>=2.0.0
transformers>=4.36.0
peft>=0.18.1
datasets>=2.14.0
accelerate>=0.25.0
bitsandbytes>=0.41.0
sentencepiece>=0.1.99
protobuf>=3.20.0
numpy>=1.24.0
tqdm>=4.65.0
```

Install them:
```bash
pip install -r requirements.txt
```

## 4️⃣ Verify Setup
```bash
python -c "import torch, transformers, peft; print('Environment OK!')"
```

---

# 🗂 Project Structure

```
llm-training/
├── scripts/
│   ├── generate_training_data.py
│   ├── train_tiny_llama_lora.py
│   ├── inference_test_tiny_llma_fixed.py
│   └── lora-tinyllama-clean/          # Training checkpoints
├── data/
│   └── training_logs_dataset.json
├── tinyllama-log-lora-clean/          # Final LoRA adapter
├── requirements.txt
└── README.md
```

---

# 🏗 Training Data Generation

The dataset is composed of **synthetic production-like logs** including:

- INFO / WARN / ERROR levels  
- Microservice names (auth, payment, kafka-stream, shipping, etc.)  
- Timestamps  
- Trace IDs & Request IDs  
- Randomized error messages  
- Instruction → Output pairs for SFT  

## ▶ Run Data Generator
```bash
cd scripts
python generate_training_data.py
python get_cleaned_training_data.py
```

Dataset saved to:
```
data/training_logs_dataset.json
```

---

# 🎯 Model Training (LoRA Fine‑Tuning)

LoRA allows fine‑tuning a large model by only training <1% of its parameters.

## ▶ Start Training
```bash
python scripts/training_with_cleaned_data.py
```

The script performs:
1. Downloads base TinyLlama model  
2. Loads dataset  
3. Applies LoRA adapters  
4. Trains for 3 epochs  
5. Saves checkpoints + final model  

Final output folder:
```
tinyllama-log-lora-clean/
```

## ⏱ Estimated Training Time

| Hardware | Time |
|----------|-----------|
| Apple M1/M2 | ~2–3 hours |
| CPU only | ~4–6 hours |
| NVIDIA 3060 | ~30–45 mins |
| NVIDIA A100 | ~15–20 mins |

---

# 🔍 Inference

## ▶ Run Inference Script
```bash
python scripts/inference_test_tiny_llma_fixed.py
```

Example input logs:
```
2026-03-17 10:09:48.845 ERROR svc=payment-service ...
2026-03-17 10:09:49.856 ERROR svc=kafka-stream ...
2026-03-17 10:09:48.329 WARN  svc=api-gateway ...
```

Example generated summary:
```
Incident Summary

Affected Services:
- payment-service
- kafka-stream
- api-gateway

Critical Issues:
1. Kafka broker unavailable
2. Authentication token invalid
3. Connection pool nearing limit

Recommendations:
- Investigate Kafka latency
- Check authentication token lifecycle
- Monitor API Gateway resource usage
```

---

# 📊 Results & Metrics

### Final Training Metrics
| Metric | Value |
|--------|--------|
| Final Loss | ~1.2–1.5 |
| Trainable Params | ~0.5% |
| LoRA Size | ~10MB |
| Base Model | ~2.2GB |

### Strengths
- Accurate detection of ERROR/WARN logs  
- Good service grouping  
- Useful DevOps recommendations  
- Stable inference  

### Limitations
- May occasionally include INFO logs  
- Works best with 5–15 log lines  
- Performance depends on synthetic patterns  

---

# 🩺 Troubleshooting

### CUDA OOM
```python
per_device_train_batch_size = 2
gradient_accumulation_steps = 2
```

### Apple Silicon Issues  
Use CPU fallback:
```python
device = "cpu"
```

### Tokenizer Padding Warning  
Already handled in training script:
```python
tokenizer.pad_token = tokenizer.eos_token
```

---

# ⚙ Advanced Usage

## ✔ Customize Dataset
Modify:
```
scripts/generate_training_data.py
```

## ✔ Tune Hyperparameters

Suggested ranges:
- learning_rate: `1e-4 → 5e-4`
- lora_r: `8 → 32`
- epochs: `2 → 5`

---

# 🚢 Deployment — Merge LoRA Into Base Model

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
model = PeftModel.from_pretrained(base, "./tinyllama-log-lora-clean")

merged = model.merge_and_unload()
merged.save_pretrained("./merged-model")
```

Merged model is **standalone** and does not require LoRA weights during inference.

---

# 📚 References

- HuggingFace Transformers Documentation  
- PEFT (Parameter-Efficient Fine-Tuning) Documentation  
- LoRA Research Paper (Hu et al., 2021)  
- TinyLlama Model Card  

---

# 📜 License

This project is intended for **educational and research purposes**.  
For model usage restrictions, refer to the official TinyLlama license.

---

# 🤝 Contributing

Pull requests and issues are welcome!  
Feel free to suggest improvements, bug fixes, or enhancements.
