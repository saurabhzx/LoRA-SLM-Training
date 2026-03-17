import random
from datetime import datetime, timedelta

NUM_LOGS = 10000

services = [
    "auth-service",
    "payment-service",
    "order-service",
    "inventory-service",
    "notification-service",
    "user-service",
    "shipping-service",
    "redis-cache",
    "kafka-stream",
    "api-gateway"
]

info_messages = [
    "Request received",
    "Processing request",
    "User authenticated",
    "Cache hit",
    "Cache miss",
    "DB query executed",
    "Event published",
    "Order validation complete",
    "Inventory check completed",
    "Notification sent"
]

warn_messages = [
    "Retry attempt",
    "High latency detected",
    "Slow database response",
    "Cache response delayed",
    "Consumer lag increasing",
    "Connection pool nearing limit",
    "API response slower than expected"
]

error_messages = [
    "Database connection timeout",
    "Redis connection failed",
    "Kafka broker unavailable",
    "Null pointer exception",
    "Payment gateway timeout",
    "Order creation failed",
    "Session store unavailable",
    "Inventory update failed",
    "Message queue publish failed",
    "Authentication token invalid"
]

levels = ["INFO", "WARN", "ERROR"]
weights = [0.75, 0.15, 0.10]

start_time = datetime.now()

def generate_trace():
    return hex(random.randint(10**7, 10**9))

def generate_request():
    return f"req-{random.randint(10000,99999)}"

logs = []

for i in range(NUM_LOGS):

    timestamp = start_time + timedelta(milliseconds=i * random.randint(50,200))

    service = random.choice(services)
    level = random.choices(levels, weights)[0]

    if level == "INFO":
        message = random.choice(info_messages)
    elif level == "WARN":
        message = random.choice(warn_messages)
    else:
        message = random.choice(error_messages)

    trace_id = generate_trace()
    request_id = generate_request()

    log_line = (
        f"{timestamp.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]} "
        f"{level} svc={service} trace={trace_id} req={request_id} msg=\"{message}\""
    )

    logs.append(log_line)

with open("production_logs_10000.txt", "w") as f:
    for log in logs:
        f.write(log + "\n")

print("Generated 10,000 production log messages in production_logs_10000.txt")