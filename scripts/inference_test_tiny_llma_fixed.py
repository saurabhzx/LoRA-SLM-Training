
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base_model = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
lora_path = "./tinyllama-log-lora-clean"  # New clean model

tokenizer = AutoTokenizer.from_pretrained(base_model)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    base_model,
    dtype=torch.float32,
    low_cpu_mem_usage=True
)

model = PeftModel.from_pretrained(model, lora_path)
device = "mps" if torch.backends.mps.is_available() else "cpu"
model = model.to(device)
model.eval()

# Test with ONLY error logs (no INFO noise)
test_logs = """2026-03-17 10:09:48.203 INFO svc=inventory-service trace=0x27300708 req=req-87788 msg="Request received"
2026-03-17 10:09:48.011 INFO svc=auth-service trace=0x1a9ba7d3 req=req-51770 msg="Notification sent"
2026-03-17 10:09:48.371 INFO svc=notification-service trace=0xd750917 req=req-70635 msg="Inventory check completed"
2026-03-17 10:09:48.515 INFO svc=auth-service trace=0x242c60ba req=req-66651 msg="Request received"
2026-03-17 10:09:48.845 ERROR svc=payment-service trace=0x1c5413f0 req=req-94462 msg="Kafka broker unavailable"
2026-03-17 10:09:48.479 INFO svc=payment-service trace=0x12b0ecdc req=req-45118 msg="Inventory check completed"
2026-03-17 10:09:49.646 INFO svc=inventory-service trace=0x85cb6d3 req=req-92996 msg="Notification sent"
2026-03-17 10:09:49.931 INFO svc=shipping-service trace=0x1bd63fc5 req=req-74900 msg="Cache hit"
2026-03-17 10:09:49.856 ERROR svc=kafka-stream trace=0x36ad124e req=req-56006 msg="Authentication token invalid"
2026-03-17 10:09:48.329 WARN svc=api-gateway trace=0x2b61ded req=req-67472 msg="Connection pool nearing limit"
2026-03-17 10:09:48.951 ERROR svc=payment-service trace=0x3675ca7b req=req-77759 msg="Null pointer exception"""

prompt = f"""<|system|>
You are an AI assistant that analyzes production ERROR logs and generates incident summaries.
</s>
<|user|>
Analyze the following ERROR logs and create a concise incident summary.

Logs:
{test_logs}
</s>
<|assistant|>
"""

inputs = tokenizer(prompt, return_tensors="pt").to(device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        temperature=0.5,
        top_p=0.9,
        repetition_penalty=1.2,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )

response = tokenizer.decode(outputs[0], skip_special_tokens=True)

if "<|assistant|>" in response:
    response = response.split("<|assistant|>")[-1].strip()

print("\n✨ CLEAN MODEL Output:")
print(response)