import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import pytest
from src import generate_data, model, workflow


@pytest.fixture(scope="module")
def pipe(tmp_path_factory):
    d = tmp_path_factory.mktemp("d")
    csv = d / "train.csv"
    generate_data.generate().to_csv(csv, index=False)
    return model.train(str(csv), str(d / "m.joblib"))


def test_classification(pipe):
    assert model.predict(pipe, "I was charged twice for my subscription")[0] == "billing"
    assert model.predict(pipe, "I forgot my password")[0] == "account"


def test_priority():
    assert workflow.get_priority("The site is down, urgent!") == "HIGH"
    assert workflow.get_priority("Tell me about features") == "NORMAL"


def test_process_ticket(pipe):
    r = workflow.process_ticket(pipe, "The app keeps crashing after the update")
    assert r["category"] == "technical" and r["priority"] == "HIGH"
