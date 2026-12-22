# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""The class-removal route: the expected name reaches the training-service."""
from types import SimpleNamespace

import pytest
import training_pb2 as trn_pb
from flask import Flask
from gateway.training import datasets, training_bp


@pytest.fixture
def removals(monkeypatch):
    calls = []

    def remove(request):
        calls.append((request.dataset_id, request.index, request.expected_name))
        return trn_pb.ClassList(classes=["A"], removed=[1])

    monkeypatch.setattr(datasets, "clients",
                        SimpleNamespace(training=SimpleNamespace(RemoveClass=remove)))
    return calls


@pytest.fixture
def client():
    app = Flask(__name__)
    app.register_blueprint(training_bp)
    return app.test_client()


@pytest.mark.parametrize("query, expected", [
    ("", ""), ("?name=cap%20%23ff0000", "cap #ff0000")])
def test_the_expected_class_is_relayed(client, removals, query, expected):
    resp = client.delete(f"/api/v1/training/datasets/d1/classes/1{query}")
    assert resp.status_code == 200 and resp.get_json() == {
        "classes": ["A"], "removed": [1]}
    assert removals == [("d1", 1, expected)]


def test_a_rename_relays_the_revision_of_its_index(client, monkeypatch):
    sent = []
    monkeypatch.setattr(datasets, "clients", SimpleNamespace(training=SimpleNamespace(
        RenameClass=lambda r: sent.append(r) or trn_pb.ClassList(classes=["B"]))))
    url = "/api/v1/training/datasets/d1/classes/0"
    assert client.put(url, json={"name": "B", "class_revision": 2}).status_code == 200
    assert client.put(url, json={"name": "B"}).status_code == 200
    assert client.put(url, json={"name": "B", "class_revision": "2"}).status_code == 400
    assert (sent[0].index, sent[0].name, sent[0].class_revision) == (0, "B", 2)
    assert len(sent) == 2 and not sent[1].HasField("class_revision")
