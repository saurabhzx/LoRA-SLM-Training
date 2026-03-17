import json
import re

INPUT_FILE = "../data/lora_training_dataset.jsonl"
OUTPUT_FILE = "../data/lora_training_dataset_clean.jsonl"

def filter_critical_logs(log_text):
    """Keep only ERROR and WARN level logs"""
    lines = log_text.split('\n')
    critical_lines = []
    
    for line in lines:
        # Match ERROR or WARN severity
        if re.search(r'\b(ERROR|WARN)\b', line):
            critical_lines.append(line)
    
    return '\n'.join(critical_lines)

# Read original dataset
with open(INPUT_FILE, "r") as f:
    original_dataset = [json.loads(line) for line in f]

print(f"Original dataset: {len(original_dataset)} samples")

# Clean dataset
cleaned_dataset = []
removed_samples = 0

for sample in original_dataset:
    original_input = sample["input"]
    cleaned_input = filter_critical_logs(original_input)
    
    # Count ERROR/WARN logs
    error_count = cleaned_input.count("ERROR")
    warn_count = cleaned_input.count("WARN")
    total_critical = error_count + warn_count
    
    # Only keep samples with at least 2 critical logs
    if total_critical >= 2:
        cleaned_dataset.append({
            "instruction": sample["instruction"],
            "input": cleaned_input,
            "output": sample["output"]
        })
    else:
        removed_samples += 1

print(f"Cleaned dataset: {len(cleaned_dataset)} samples")
print(f"Removed samples: {removed_samples}")

# Write cleaned dataset
with open(OUTPUT_FILE, "w") as f:
    for item in cleaned_dataset:
        f.write(json.dumps(item) + "\n")

print(f"\n✅ Clean dataset saved to: {OUTPUT_FILE}")