"""Agent loop and API tests using a fake LLM client (no API key or network needed)."""
from types import SimpleNamespace as NS

from fastapi.testclient import TestClient

from app import main
from app.agent import FinanceAgent


class FakeLLM:
    """First call requests the loan_emi tool; second call returns a final answer."""

    def __init__(self):
        self.calls = []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            tc = NS(id="call_1", function=NS(
                name="loan_emi", arguments='{"principal": 2500000, "annual_rate_percent": 8.5, "tenure_months": 240}'))
            msg = NS(content=None, tool_calls=[tc])
        else:
            tool_msg = kwargs["messages"][-1]
            assert tool_msg["role"] == "tool" and "21695.58" in tool_msg["content"]
            msg = NS(content="Your EMI is ₹21,695.55.", tool_calls=None)
        return NS(choices=[NS(message=msg)])


def test_agent_runs_tool_then_answers():
    fake = FakeLLM()
    out = FinanceAgent(client=fake, model="test").run([{"role": "user", "content": "EMI for 25L?"}])
    assert out["reply"] == "Your EMI is ₹21,695.55."
    assert out["steps"][0]["tool"] == "loan_emi"
    assert out["steps"][0]["result"]["monthly_emi"] == 21695.58
    assert len(fake.calls) == 2


def test_chat_endpoint(monkeypatch):
    monkeypatch.setattr(main, "_agent", FinanceAgent(client=FakeLLM(), model="test"))
    client = TestClient(main.app)
    r = client.post("/api/chat", json={"messages": [{"role": "user", "content": "EMI?"}]})
    assert r.status_code == 200 and r.json()["steps"][0]["tool"] == "loan_emi"
    assert client.get("/api/health").json() == {"status": "ok"}
    assert "FinMate" in client.get("/").text


def test_chat_validates_input():
    client = TestClient(main.app)
    assert client.post("/api/chat", json={"messages": []}).status_code == 422
