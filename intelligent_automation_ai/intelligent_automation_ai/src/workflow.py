"""Automation component: routes tickets using AI predictions + business rules."""
import datetime as dt
import pandas as pd
from src.model import predict

TEAMS = {
    "billing": "Finance Team",
    "technical": "Tech Support Team",
    "account": "Account Services Team",
    "general": "Customer Care Team",
}
REPLIES = {
    "billing": "Thanks for contacting us. Our finance team is reviewing your billing request.",
    "technical": "Sorry for the trouble. Our technical team has been notified and will investigate.",
    "account": "We received your account request. Our team will help you shortly.",
    "general": "Thanks for reaching out! A customer care agent will reply soon.",
}
URGENT_WORDS = {"urgent", "asap", "down", "immediately", "twice", "crash", "crashing", "locked"}
CONFIDENCE_THRESHOLD = 0.40


def get_priority(text: str) -> str:
    words = set(text.lower().replace(",", " ").replace("!", " ").replace(".", " ").split())
    return "HIGH" if words & URGENT_WORDS else "NORMAL"


def process_ticket(pipe, text: str) -> dict:
    category, conf = predict(pipe, text)
    if conf < CONFIDENCE_THRESHOLD:  # not sure -> human review
        team, reply, status = "Human Review Queue", "Your request is being reviewed by an agent.", "NEEDS_REVIEW"
    else:
        team, reply, status = TEAMS[category], REPLIES[category], "AUTO_ROUTED"
    return {
        "text": text, "category": category, "confidence": round(conf, 2),
        "priority": get_priority(text), "assigned_to": team,
        "auto_reply": reply, "status": status,
        "processed_at": dt.datetime.now().isoformat(timespec="seconds"),
    }


def run_batch(pipe, input_csv: str, output_csv: str) -> pd.DataFrame:
    tickets = pd.read_csv(input_csv)
    results = pd.DataFrame([process_ticket(pipe, t) for t in tickets["text"]])
    if "id" in tickets:
        results.insert(0, "id", tickets["id"])
    results.to_csv(output_csv, index=False)
    return results
