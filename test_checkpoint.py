import support_graph as sg

FAKE_DRAFT = "We're so sorry. A support specialist will review this."


def fake_models(monkeypatch):
    monkeypatch.setattr(sg, "plan_turn", lambda messages: sg.Plan(skills=[], escalate=True))
    monkeypatch.setattr(sg, "draft_text", lambda messages: FAKE_DRAFT)


def test_no_path_means_in_memory():
    assert isinstance(sg.make_checkpointer(None), sg.InMemorySaver)
    assert isinstance(sg.make_checkpointer(""), sg.InMemorySaver)


def test_paused_review_survives_restart(monkeypatch, tmp_path):
    fake_models(monkeypatch)
    db_path = str(tmp_path / "state" / "checkpoints.sqlite")

    first_app = sg.build_graph(sg.make_checkpointer(db_path))
    sg.run_turn("My order arrived broken. ravi@example.com", "ravi", first_app)
    assert sg.pending_review("ravi", first_app) is not None

    restarted_app = sg.build_graph(sg.make_checkpointer(db_path))
    review = sg.pending_review("ravi", restarted_app)
    assert review["draft"] == FAKE_DRAFT

    result = sg.resume_review("ravi", {"action": "approve"}, restarted_app)
    assert result["trace"][-1] == "create_ticket"
    assert result["reply"].startswith(FAKE_DRAFT)


def test_memory_does_not_survive_without_a_database(monkeypatch):
    fake_models(monkeypatch)

    first_app = sg.build_graph()
    sg.run_turn("My order arrived broken", "ravi", first_app)

    restarted_app = sg.build_graph()
    assert sg.pending_review("ravi", restarted_app) is None