"""Generate a small synthetic training dataset of customer support messages."""
import random
import pandas as pd

TEMPLATES = {
    "billing": [
        "I was charged twice for my {thing}",
        "Please refund my last {thing} payment",
        "My invoice shows the wrong amount for {thing}",
        "How can I update my credit card for the {thing}?",
        "I did not authorise this charge on my {thing}",
        "Where can I download the receipt for my {thing}?",
    ],
    "technical": [
        "The {thing} keeps crashing when I open it",
        "I get an error message when I try to use the {thing}",
        "The {thing} is not working after the latest update",
        "The {thing} is very slow and sometimes freezes",
        "Cannot connect to the {thing}, it shows a timeout",
        "The {thing} is down, nothing loads at all",
    ],
    "account": [
        "I forgot my password and cannot log in to my {thing}",
        "Please delete my {thing} account",
        "How do I change the email address on my {thing}?",
        "My {thing} account has been locked",
        "I want to enable two factor authentication on my {thing}",
        "I did not receive the verification code for my {thing}",
    ],
    "general": [
        "What are your opening hours for {thing} support?",
        "Do you offer a discount on the {thing}?",
        "Can you tell me more about the {thing} features?",
        "I would like to give feedback about the {thing}",
        "Is the {thing} available in other countries?",
        "Who can I talk to about a partnership for the {thing}?",
    ],
}
THINGS = ["subscription", "mobile app", "dashboard", "website", "premium plan",
          "service", "portal", "software", "order", "profile"]
SUFFIXES = ["", "", " Thanks.", " Please help.", " This is urgent!", " Regards, Sam"]


def generate(n_per_class: int = 80, seed: int = 42) -> pd.DataFrame:
    rnd = random.Random(seed)
    rows = []
    for label, templates in TEMPLATES.items():
        for _ in range(n_per_class):
            text = rnd.choice(templates).format(thing=rnd.choice(THINGS)) + rnd.choice(SUFFIXES)
            rows.append({"text": text, "category": label})
    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


if __name__ == "__main__":
    generate().to_csv("data/training_data.csv", index=False)
    pd.DataFrame({"id": range(1, 9), "text": [
        "I was charged twice this month, please refund me asap",
        "The dashboard is down and nothing loads, urgent!",
        "I forgot my password and my account is locked",
        "Do you offer a student discount on the premium plan?",
        "App keeps crashing after the update",
        "Please update my credit card details",
        "How do I enable two factor authentication?",
        "Who can I talk to about a partnership?",
    ]}).to_csv("data/incoming_tickets.csv", index=False)
    print("Created data/training_data.csv and data/incoming_tickets.csv")
