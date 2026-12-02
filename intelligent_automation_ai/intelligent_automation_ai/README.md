# Intelligent Automation Using Artificial Intelligence

A simple base project showing how AI (machine learning) can automate a business process:
**customer-support ticket handling**.

## What it does
1. **AI** – a TF-IDF + Logistic Regression model reads a ticket and predicts its category
   (billing / technical / account / general) with a confidence score.
2. **Automation** – a workflow engine then, with no human involvement:
   - routes the ticket to the right team
   - sets priority using rules (e.g. "urgent", "down", "twice")
   - sends an automatic reply
   - flags low-confidence tickets for human review
   - saves everything to `output/processed_tickets.csv`

```
Incoming ticket -> AI classifier -> Rules (priority/confidence) -> Route + Auto-reply -> CSV log
```

## Setup
```bash
pip install -r requirements.txt
python main.py setup                 # generates data and trains the model
python main.py batch                 # automates data/incoming_tickets.csv
python main.py ask "I was charged twice, please refund asap"
pytest                               # run tests
```

## Structure
```
main.py              CLI entry point
src/generate_data.py synthetic dataset generator
src/model.py         train / load / predict
src/workflow.py      automation logic (routing, priority, replies)
tests/               unit tests
```

## Ideas to extend
Use real data, add email/Slack integration, a Flask/Streamlit UI, or swap in a transformer / LLM classifier.
