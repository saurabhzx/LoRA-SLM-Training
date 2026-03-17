import json
import random

INPUT_FILE = "../data/production_logs_10000.txt"
OUTPUT_FILE = "../data/lora_training_dataset.jsonl"

CHUNK_SIZE = 20   # logs per training example

# incident templates for synthetic labeling
incident_patterns = {
    "Redis connection failed": {
        "root": "Redis cache failure",
        "impact": "Session and authentication failures",
        "service": "auth-service"
    },
    "Database connection timeout": {
        "root": "Database connectivity issue",
        "impact": "Order and inventory operations failing",
        "service": "order-service"
    },
    "Payment gateway timeout": {
        "root": "External payment provider latency",
        "impact": "Checkout failures",
        "service": "payment-service"
    },
    "Kafka broker unavailable": {
        "root": "Event streaming pipeline failure",
        "impact": "Event processing delay",
        "service": "kafka-stream"
    },
    "Inventory update failed": {
        "root": "Inventory database write failure",
        "impact": "Stock updates failing",
        "service": "inventory-service"
    }
}


def detect_incident(log_chunk):
    for key in incident_patterns:
        for log in log_chunk:
            if key in log:
                p = incident_patterns[key]

                return f"""
Incident Summary

Root cause:
{p['root']}

Impact:
{p['impact']}

Affected service:
{p['service']}
""".strip()

    return """
Incident Summary

Root cause:
No critical failure detected

Impact:
Normal operation with minor warnings

Affected service:
None
""".strip()


# read logs
with open(INPUT_FILE, "r") as f:
    logs = [l.strip() for l in f.readlines()]


dataset = []

for i in range(0, len(logs), CHUNK_SIZE):

    chunk = logs[i:i+CHUNK_SIZE]

    input_logs = "\n".join(chunk)

    summary = detect_incident(chunk)

    example = {
        "instruction": "Analyze the following production logs and generate an incident summary.",
        "input": input_logs,
        "output": summary
    }

    dataset.append(example)


# write jsonl dataset
with open(OUTPUT_FILE, "w") as f:
    for item in dataset:
        f.write(json.dumps(item) + "\n")


print(f"Dataset created with {len(dataset)} training samples.")
print("Saved to:", OUTPUT_FILE)