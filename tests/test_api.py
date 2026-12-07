"""
Tests for the console's HTTP layer.

These check that the API exposes the engine faithfully — that context actually
changes the diagnosis, that a bad request is refused rather than guessed at,
and that the ground truth needed to score the classifier never leaks into a
response the agent could have read.
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def simulate(client, **overrides):
    body = {
        "rail": "CARD",
        "error_code": "05",
        "error_message": "declined",
        "amount_inr": 3500,
        "issuer_bank": "HDFC",
        "bank_health_multiple": 1.0,
        "days_to_salary": 9.0,
        "customer_segment": "returning",
        "prior_failures_30d": 0,
        "is_recurring": False,
    }
    body.update(overrides)
    r = client.post("/api/simulate", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_health_reports_a_loaded_ledger(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["failures_loaded"] > 0


def test_queue_rows_carry_a_decision_not_just_a_decline(client):
    """A queue entry is only useful if something has already been decided."""
    body = client.get("/api/queue?limit=5").json()
    assert body["items"]
    for item in body["items"]:
        assert item["cause_label"]
        assert item["action"]
        assert 0.0 <= item["confidence"] <= 1.0


def test_queue_filters_narrow_the_result(client):
    flagged = client.get("/api/queue?limit=50&flagged_only=true").json()
    for item in flagged["items"]:
        assert item["needs_review"] is True

    upi = client.get("/api/queue?limit=20&rail=UPI").json()
    for item in upi["items"]:
        assert item["rail"] == "UPI"


def test_payment_detail_includes_the_baseline_to_compare_against(client):
    """A plan on its own is a claim; the comparison is the argument."""
    txn_id = client.get("/api/queue?limit=1").json()["items"][0]["txn_id"]
    d = client.get(f"/api/payment/{txn_id}").json()
    assert d["diagnosis"]["cause"]
    assert d["baseline_plan"]["attempts"], "fixed schedule should always attempt"
    assert len(d["baseline_plan"]["attempts"]) == 3


def test_unknown_payment_is_a_404(client):
    assert client.get("/api/payment/txn_does_not_exist").status_code == 404


def test_bank_health_changes_the_diagnosis(client):
    """
    The fleet-level signal is the console's headline claim, so it is worth a
    test: the same useless error code must read differently when the bank is
    visibly falling over.
    """
    quiet = simulate(client, rail="UPI", error_code="GATEWAY_ERROR",
                     error_message="Error", bank_health_multiple=1.0)
    burst = simulate(client, rail="UPI", error_code="GATEWAY_ERROR",
                     error_message="Error", bank_health_multiple=7.0)
    assert burst["diagnosis"]["cause"] == "BANK_DOWNTIME"
    assert quiet["diagnosis"]["cause"] != "BANK_DOWNTIME"


def test_ticket_size_changes_the_diagnosis(client):
    """Code 05 is ambiguous; a large ticket should tip it toward risk."""
    small = simulate(client, amount_inr=2000)
    large = simulate(client, amount_inr=90000)
    assert small["diagnosis"]["cause"] != large["diagnosis"]["cause"]


def test_unambiguous_code_resolves_without_context(client):
    body = simulate(client, rail="CARD", error_code="54", error_message="")
    assert body["diagnosis"]["cause"] == "CARD_EXPIRED"
    assert body["diagnosis"]["tier"] == "code"
    assert body["diagnosis"]["confidence"] > 0.9


def test_dead_instrument_plans_a_rail_switch(client):
    body = simulate(client, rail="CARD", error_code="54", error_message="")
    first = body["plan"]["attempts"][0]
    assert first["switched_rail"] is True
    assert first["rail"] != "CARD"


def test_repeat_attempts_are_marked_rather_than_repeated(client):
    """The interface relies on this flag to avoid printing one reason thrice."""
    body = simulate(client, rail="UPI", error_code="GATEWAY_ERROR",
                    error_message="Error", bank_health_multiple=5.0)
    attempts = body["plan"]["attempts"]
    assert attempts[0]["repeats_previous"] is False
    if len(attempts) > 1:
        assert any(a["repeats_previous"] for a in attempts[1:])


def test_unknown_rail_is_refused(client):
    r = client.post("/api/simulate", json={"rail": "CARRIER_PIGEON", "error_code": "05"})
    assert r.status_code == 422


def test_negative_amount_is_refused(client):
    r = client.post("/api/simulate", json={"rail": "UPI", "amount_inr": -50})
    assert r.status_code == 422


def test_simulation_never_returns_ground_truth(client):
    """
    An invented failure has no recorded cause, and the agent must never be
    handed one. If this key ever appears, the console would be scoring itself
    against an answer it could read.
    """
    body = simulate(client)
    assert "ground_truth" not in body
    assert "latent" not in str(body).lower()


def test_reference_exposes_ambiguity(client):
    """The simulator's code picker needs to show which codes cannot be looked up."""
    ref = client.get("/api/reference").json()
    by_code = {c["code"]: c for c in ref["codes"]}
    assert by_code["05"]["ambiguous"] is True
    assert by_code["54"]["ambiguous"] is False
    assert ref["banks"] and ref["segments"] and ref["rails"]
