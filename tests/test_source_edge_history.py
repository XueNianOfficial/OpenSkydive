"""Read-only reproduction of the preregistered public-history shadow report."""

import json

from openskydive.transient.source_edge_study import REPORT, analyze


def test_public_history_is_unchanged_and_source_edge_is_not_action_authorization():
    data = analyze()
    assert data == json.loads(REPORT.read_text(encoding="utf-8"))
    combined = data["combined"]
    ledger, policies = combined["ledger"], combined["policies"]
    assert combined["C_requests"] == 120
    assert ledger["raw"] == ledger["raw_nonmissing"] == 15196
    assert ledger["filtered_nonmissing"] == 1649 and ledger["suppressed"] == 13547
    assert ledger["conflicts"] == ledger["anomalies"] == 0
    raw, edge = policies["all"], policies["edge"]
    assert raw["windows"] == edge["windows"] == 960
    assert raw["has_strict"] == edge["has_strict"] == 815
    assert raw["strict_under_30"] == edge["strict_under_30"] == 312
    assert edge["first_strict_identity_changed"] == 0
    assert edge["cached_retained"] == 120 and edge["first_wrong"] == 227
    assert raw["window_wrong"] == 899 and edge["window_wrong"] == 228
    assert policies["noncached"]["whole_stream"] == 1529
    assert policies["route_change"]["lost_strict"] == 53
    assert data["no_action_authorization"] is True