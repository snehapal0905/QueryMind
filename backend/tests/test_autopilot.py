"""The agent loop with a scripted model: approvals, error recovery, number check, limits."""
import pytest

from app.agents import autopilot
from app.agents.autopilot import unsupported_numbers
from app.database import SessionLocal
from app.database.models import AgentSession
from app.llm import chat as llm_chat
from app.llm.chat import ToolCall, Turn


class ScriptedChat(llm_chat.Chat):
    """Plays back a list of turns and records what the loop sent."""

    def __init__(self, turns):
        super().__init__("scripted", "", [])
        self.turns, self.users, self.results = list(turns), [], []

    def add_user(self, text): self.users.append(text)
    def add_assistant(self, text): pass
    def add_results(self, results): self.results.append(results)

    def stream(self):
        self.turn = self.turns.pop(0)
        yield self.turn.text


def sql(query, id="c1"):
    return Turn("", [ToolCall(id, "run_sql", {"sql": query})])


@pytest.fixture
def agent(retail, monkeypatch):
    """agent(turns) -> (send, decide, chat); each returns the list of events."""
    db = SessionLocal()

    def make(turns):
        chat = ScriptedChat(turns)
        monkeypatch.setattr(llm_chat, "options", lambda: [{"id": "test:scripted"}])
        monkeypatch.setattr(llm_chat, "open_chat", lambda *a: chat)
        row = AgentSession(title="t", events=[])
        db.add(row)
        db.commit()
        return (lambda text, **k: list(autopilot.send(db, row, text, **k)),
                lambda cid, ok: list(autopilot.decide(db, row, cid, ok)), chat, row)
    yield make
    db.close()


def kinds(events):
    return [e["type"] for e in events if e["type"] not in {"delta", "status"}]


def test_tool_then_answer(agent):
    send, _, chat, row = agent([sql("SELECT COUNT(*) AS n FROM retail_sales"), Turn("There are 20,000 rows.")])
    events = send("How many rows?")
    assert kinds(events) == ["user", "tool_call", "tool_result", "message"]
    assert events[-2]["unsupported"] == []
    assert row.status == "idle" and len(row.events) == 4


def test_failed_query_goes_back_to_the_model_with_the_metric_formula(agent):
    send, _, chat, _ = agent([sql("SELECT SUM(revenue) FROM retail_sales"), Turn("Done.")])
    send("Revenue?")
    _, text, is_error = chat.results[0][0]
    assert is_error and "SUM(quantity * unit_price * (1 - discount))" in text


def test_invented_number_is_sent_back_once_then_marked(agent):
    send, _, chat, _ = agent([sql("SELECT COUNT(*) AS n FROM retail_sales"), Turn("That is 99.4% of sales."),
                              Turn("It is 88.8% of sales.")])
    events = send("Share?")
    assert "check" in kinds(events) and "99.4" in chat.users[-1]
    assert events[-2]["unsupported"] == [88.8]


def test_python_waits_for_approval_and_can_be_declined(agent, monkeypatch):
    from app.config import settings
    object.__setattr__(settings, "local_mode", True)
    try:
        call = Turn("", [ToolCall("p1", "run_python", {"code": "print(6*7)"}), ToolCall("p2", "list_datasets", {})])
        send, decide, chat, row = agent([call, Turn("Declined, so I stopped.")])
        events = send("Run code")
        assert kinds(events)[-1] == "approval" and row.status == "awaiting_approval"
        assert not any(e["type"] == "tool_result" for e in events)  # nothing ran yet
        assert decide("wrong-id", True)[0]["type"] == "error"
        events = decide("p1", False)
        assert kinds(events) == ["decision", "tool_result", "tool_result", "message"]
        assert [bad for _, _, bad in chat.results[0]] == [True, False]  # one result per call, in one message

        send, decide, chat, _ = agent([Turn("", [ToolCall("p1", "run_python", {"code": "print(6*7)"})]), Turn("It printed 42.")])
        send("Run code")
        events = decide("p1", True)
        assert events[1]["result"]["output"] == "42" and events[-2]["unsupported"] == []
    finally:
        object.__setattr__(settings, "local_mode", False)


def test_new_message_while_waiting_answers_the_open_call(agent):
    call = Turn("", [ToolCall("d1", "delete_dataset", {"dataset": "retail_sales"})])
    send, _, chat, _ = agent([call, Turn("OK, kept.")])
    assert kinds(send("Delete it"))[-1] == "approval"
    send("Actually, keep it")
    assert "Not run" in chat.results[0][0][1]


def test_step_limit_stops_a_looping_model(agent):
    send, *_ = agent([sql("SELECT 1 AS one FROM retail_sales LIMIT 1", f"c{i}") for i in range(50)])
    events = send("Loop")
    assert "stopped after" in events[-2]["text"]


def test_builtin_mode_needs_no_model(client, retail):
    r = client.post("/api/autopilot/message", json={"text": "Which region has the highest revenue?", "model": "builtin"})
    assert '"West ranks first' in r.text


@pytest.mark.parametrize("text, evidence, bad", [
    ("Revenue was 1,744,460.60", [1744460.6], []),
    ("about 1.74 million", [1744460.6], []),
    ("about 1.8 million", [1744460.6], [1800000.0]),
    ("roughly 1,740,000", [1744460.6], []),
    ("a 35.2% share", [0.3521], []),
    ("a 35.2% share", [35.21], []),
    ("99.4% of the total", [1, 1880286.73], [99.4]),
    ("the top 5 in 2024", [], []),
    ("5% of the total", [], [5.0]),
    ("fell by 12.5", [-12.5], []),
    ("on 2024-03-01", [], []),
])
def test_number_check(text, evidence, bad):
    assert unsupported_numbers(text, evidence) == bad
