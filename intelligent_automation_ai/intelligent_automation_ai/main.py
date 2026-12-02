"""Intelligent Automation Using Artificial Intelligence - command line entry point.

Usage:
  python main.py setup              # create sample data + train model
  python main.py batch              # process data/incoming_tickets.csv
  python main.py ask "your message" # process a single message
"""
import os
import sys
import pandas as pd

from src import generate_data, model, workflow


def setup():
    generate_data.generate().to_csv("data/training_data.csv", index=False)
    os.system(f"{sys.executable} -m src.generate_data")
    model.train()


def batch():
    pipe = model.load()
    res = workflow.run_batch(pipe, "data/incoming_tickets.csv", "output/processed_tickets.csv")
    pd.set_option("display.width", 200, "display.max_colwidth", 50)
    print(res[["id", "text", "category", "confidence", "priority", "assigned_to", "status"]])
    print("\nSaved to output/processed_tickets.csv")


def ask(text):
    r = workflow.process_ticket(model.load(), text)
    for k, v in r.items():
        print(f"{k:13}: {v}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "setup":
        setup()
    elif cmd == "batch":
        batch()
    elif cmd == "ask" and len(sys.argv) > 2:
        ask(" ".join(sys.argv[2:]))
    else:
        print(__doc__)
