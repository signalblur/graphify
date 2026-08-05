"""Tests for the multi-project workspace (graphify/workspace.py) and its integration
with the global graph."""
from __future__ import annotations

import json
from contextlib import contextmanager
from unittest.mock import patch

import networkx as nx
import pytest

from graphify.workspace import (
    DECLARED,
    INFERRED,
    WorkspaceError,
    apply_links,
    infer_links,
    resolve_endpoint,
    workspace_link,
    workspace_list,
    workspace_unlink,
)


# ── helpers ──────────────────────────────────────────────────────────────────

def _make_graph(nodes, edges=None):
    G = nx.Graph()
    for n in nodes:
        nid = n["id"]
        G.add_node(nid, **{k: v for k, v in n.items() if k != "id"})
    for e in (edges or []):
        G.add_edge(
            e["source"],
            e["target"],
            **{k: v for k, v in e.items() if k not in ("source", "target")},
        )
    return G


def _graph_to_json(G, path):
    from networkx.readwrite import json_graph as jg
    try:
        data = jg.node_link_data(G, edges="links")
    except TypeError:
        data = jg.node_link_data(G)
    path.write_text(json.dumps(data), encoding="utf-8")


@contextmanager
def _sandbox(tmp_path):
    """Point both the global graph and the workspace manifest at tmp_path.

    Both modules bind their paths at import time from ``Path.home()``, so the autouse
    HOME fixture in conftest cannot reach them — the same reason test_global_graph.py
    patches these constants directly.
    """
    gdir = tmp_path / ".graphify"
    with patch("graphify.global_graph._GLOBAL_DIR", gdir), \
         patch("graphify.global_graph._GLOBAL_GRAPH", gdir / "global-graph.json"), \
         patch("graphify.global_graph._GLOBAL_MANIFEST", gdir / "global-manifest.json"), \
         patch("graphify.workspace._GRAPHIFY_DIR", gdir), \
         patch("graphify.workspace._WORKSPACE_FILE", gdir / "workspace.json"):
        yield gdir


def _write_repo_graph(tmp_path, name, nodes):
    path = tmp_path / f"{name}.json"
    _graph_to_json(_make_graph(nodes), path)
    return path


def _node(nid, label, source_file="src/mod.py"):
    return {"id": nid, "label": label, "source_file": source_file, "file_type": "code"}


def _cross_edges(G):
    return [(u, v, d) for u, v, d in G.edges(data=True) if d.get("cross_repo")]


# ── declaring links ──────────────────────────────────────────────────────────

def test_link_rejects_same_repo(tmp_path):
    with _sandbox(tmp_path):
        with pytest.raises(WorkspaceError, match="two different repos"):
            workspace_link("repoA", "x", "repoA", "y")


def test_link_is_recorded_and_deduped(tmp_path):
    with _sandbox(tmp_path):
        workspace_link("repoA", "a1", "repoB", "b1", evidence="first")
        workspace_link("repoA", "a1", "repoB", "b1", evidence="second")
        links = workspace_list()
        assert len(links) == 1, "re-declaring the same link should update, not append"
        assert links[0]["evidence"] == "second"
        assert links[0]["provenance"] == DECLARED
        assert links[0]["confidence_score"] == 1.0


def test_same_endpoints_different_relations_coexist(tmp_path):
    with _sandbox(tmp_path):
        workspace_link("repoA", "a1", "repoB", "b1", relation="calls")
        workspace_link("repoA", "a1", "repoB", "b1", relation="uses")
        assert len(workspace_list()) == 2


def test_unlink_removes(tmp_path):
    with _sandbox(tmp_path):
        workspace_link("repoA", "a1", "repoB", "b1", relation="calls")
        assert workspace_unlink("repoA", "a1", "repoB", "b1", relation="calls") == 1
        assert workspace_list() == []


def test_unlink_without_relation_removes_all(tmp_path):
    with _sandbox(tmp_path):
        workspace_link("repoA", "a1", "repoB", "b1", relation="calls")
        workspace_link("repoA", "a1", "repoB", "b1", relation="uses")
        assert workspace_unlink("repoA", "a1", "repoB", "b1") == 2


# ── endpoint resolution ──────────────────────────────────────────────────────

def _two_repo_graph():
    return _make_graph([
        {"id": "repoA::a1", "label": "ApiClient", "repo": "repoA", "local_id": "a1",
         "source_file": "src/client.py"},
        {"id": "repoB::b1", "label": "GraphqlHandler", "repo": "repoB", "local_id": "b1",
         "source_file": "src/handler.py"},
    ])


def test_resolve_accepts_prefixed_id_local_id_and_label():
    G = _two_repo_graph()
    assert resolve_endpoint(G, "repoA", "repoA::a1") == "repoA::a1"
    assert resolve_endpoint(G, "repoA", "a1") == "repoA::a1"
    assert resolve_endpoint(G, "repoA", "ApiClient") == "repoA::a1"
    assert resolve_endpoint(G, "repoA", "apiclient") == "repoA::a1"


def test_resolve_unknown_node_raises_lookup_error():
    G = _two_repo_graph()
    with pytest.raises(LookupError, match="no node matching"):
        resolve_endpoint(G, "repoA", "NotThere")


def test_resolve_unknown_repo_raises_lookup_error():
    G = _two_repo_graph()
    with pytest.raises(LookupError, match="no nodes in the global graph"):
        resolve_endpoint(G, "repoZ", "anything")


def test_resolve_ambiguous_label_refuses_to_guess():
    G = _make_graph([
        {"id": "repoA::a1", "label": "Handler", "repo": "repoA", "local_id": "a1",
         "source_file": "src/one.py"},
        {"id": "repoA::a2", "label": "Handler", "repo": "repoA", "local_id": "a2",
         "source_file": "src/two.py"},
    ])
    with pytest.raises(WorkspaceError, match="ambiguous"):
        resolve_endpoint(G, "repoA", "Handler")


# ── applying links ───────────────────────────────────────────────────────────

def test_apply_links_stamps_declared_edge_inside_valid_enum(tmp_path):
    from graphify.validate import VALID_CONFIDENCES

    with _sandbox(tmp_path):
        workspace_link("repoA", "a1", "repoB", "b1", relation="calls", evidence="mobile -> api")
        G = _two_repo_graph()
        result = apply_links(G)

        assert result["applied"] == 1
        assert result["pending"] == []
        attrs = G.edges["repoA::a1", "repoB::b1"]
        assert attrs["relation"] == "calls"
        assert attrs["confidence"] == "EXTRACTED"
        assert attrs["confidence"] in VALID_CONFIDENCES
        assert attrs["confidence_score"] == 1.0
        assert attrs["cross_repo"] is True
        assert attrs["link_provenance"] == DECLARED
        assert attrs["evidence"] == "mobile -> api"


def test_cross_repo_edge_records_direction_markers(tmp_path):
    """The global graph is undirected, so the stored arc may come back flipped. Direction
    has to ride in _src/_tgt or impact analysis reads the dependency backwards."""
    with _sandbox(tmp_path):
        workspace_link("repoA", "a1", "repoB", "b1", relation="calls")
        G = _two_repo_graph()
        apply_links(G)
        attrs = G.edges["repoA::a1", "repoB::b1"]
        assert attrs["_src"] == "repoA::a1"
        assert attrs["_tgt"] == "repoB::b1"


def test_affected_follows_direction_markers_over_a_flipped_arc():
    """Reproduces the real failure: networkx serialized the cross-repo edge reversed, so
    'who breaks if the callee changes' returned nothing."""
    from graphify.affected import affected_nodes

    G = nx.DiGraph()
    G.add_node("app::client", label="ApiClient", repo="app", source_file="src/client.ts")
    G.add_node("api::handler", label="GraphqlHandler", repo="api", source_file="h.py")
    # Arc stored backwards; the markers carry the truth: app::client calls api::handler.
    G.add_edge("api::handler", "app::client", relation="calls",
               _src="app::client", _tgt="api::handler")

    hits = affected_nodes(G, "api::handler", depth=2)
    assert [h.node_id for h in hits] == ["app::client"], (
        "changing the api handler must surface the app client that calls it"
    )


def test_affected_ignores_markerless_edges_in_the_wrong_direction():
    """Without markers the stored arc is all there is — behaviour must not change."""
    from graphify.affected import affected_nodes

    G = nx.DiGraph()
    G.add_node("a", label="A", source_file="a.py")
    G.add_node("b", label="B", source_file="b.py")
    G.add_edge("a", "b", relation="calls")

    assert [h.node_id for h in affected_nodes(G, "b", depth=2)] == ["a"]
    assert affected_nodes(G, "a", depth=2) == []


def test_apply_links_is_idempotent(tmp_path):
    with _sandbox(tmp_path):
        workspace_link("repoA", "a1", "repoB", "b1")
        G = _two_repo_graph()
        apply_links(G)
        apply_links(G)
        assert len(_cross_edges(G)) == 1


def test_link_to_missing_repo_is_pending_not_an_error(tmp_path):
    with _sandbox(tmp_path):
        workspace_link("repoA", "a1", "repoNotBuiltYet", "z9")
        result = apply_links(_two_repo_graph())
        assert result["applied"] == 0
        assert len(result["pending"]) == 1
        assert "repoNotBuiltYet" in result["pending"][0]["reason"]


def test_declared_only_filters_inferred_links(tmp_path):
    with _sandbox(tmp_path):
        workspace_link("repoA", "a1", "repoB", "b1", relation="calls")
        workspace_link("repoA", "a1", "repoB", "b1", relation="uses",
                       provenance=INFERRED, confidence_score=0.75, evidence="guess")

        strict = apply_links(_two_repo_graph(), declared_only=True)
        assert strict["applied"] == 1

        loose = apply_links(_two_repo_graph())
        assert loose["applied"] == 2


def test_inferred_edge_is_labelled_inferred(tmp_path):
    with _sandbox(tmp_path):
        workspace_link("repoA", "a1", "repoB", "b1", provenance=INFERRED,
                       confidence_score=0.75, evidence="identical symbol name")
        G = _two_repo_graph()
        apply_links(G)
        attrs = G.edges["repoA::a1", "repoB::b1"]
        assert attrs["confidence"] == "INFERRED"
        assert attrs["link_provenance"] == INFERRED
        assert attrs["confidence_score"] == 0.75


# ── durability across a global add cycle (the reason this lives in the engine) ─

def test_declared_link_survives_repo_readd(tmp_path):
    """A re-add prunes the repo's nodes with remove_nodes_from, which drops incident
    edges. Without re-application inside global_add the cross-repo link would be gone."""
    from graphify.global_graph import global_add, global_load_graph, global_sync_links

    with _sandbox(tmp_path):
        a = _write_repo_graph(tmp_path, "a", [_node("a1", "ApiClient", "src/client.py")])
        b = _write_repo_graph(tmp_path, "b", [_node("b1", "GraphqlHandler", "src/handler.py")])
        global_add(a, "repoA")
        global_add(b, "repoB")

        # workspace_link records the assertion; sync materializes it into the graph.
        # `graphify workspace link` does both, but the library keeps them separate so
        # recording many inferred links costs one graph write, not one per link.
        workspace_link("repoA", "a1", "repoB", "b1", relation="calls")
        assert global_sync_links()["applied"] == 1
        assert len(_cross_edges(global_load_graph())) == 1

        # Re-add repoA with changed content so the hash differs and it is not skipped.
        _graph_to_json(
            _make_graph([
                _node("a1", "ApiClient", "src/client.py"),
                _node("a2", "RetryPolicy", "src/retry.py"),
            ]),
            a,
        )
        result = global_add(a, "repoA")

        assert result["skipped"] is False
        assert result["links_applied"] == 1
        surviving = _cross_edges(global_load_graph())
        assert len(surviving) == 1, "cross-repo link was severed by the re-add"


def test_global_remove_drops_links_for_that_repo(tmp_path):
    from graphify.global_graph import global_add, global_remove

    with _sandbox(tmp_path):
        a = _write_repo_graph(tmp_path, "a", [_node("a1", "ApiClient")])
        b = _write_repo_graph(tmp_path, "b", [_node("b1", "GraphqlHandler")])
        global_add(a, "repoA")
        global_add(b, "repoB")
        workspace_link("repoA", "a1", "repoB", "b1")
        assert len(workspace_list()) == 1

        global_remove("repoB")
        assert workspace_list() == [], "links to a removed repo should not linger"


def test_sync_applies_links_declared_after_the_adds(tmp_path):
    from graphify.global_graph import global_add, global_load_graph, global_sync_links

    with _sandbox(tmp_path):
        a = _write_repo_graph(tmp_path, "a", [_node("a1", "ApiClient")])
        b = _write_repo_graph(tmp_path, "b", [_node("b1", "GraphqlHandler")])
        global_add(a, "repoA")
        global_add(b, "repoB")

        # Record without going through the CLI, which syncs on your behalf.
        from graphify import workspace as ws
        manifest = {"version": 1, "links": [{
            "source_repo": "repoA", "source": "a1",
            "target_repo": "repoB", "target": "b1",
            "relation": "uses", "provenance": DECLARED,
            "confidence_score": 1.0, "evidence": "", "added_at": "2026-08-04T00:00:00+00:00",
        }]}
        ws._save_workspace(manifest)

        assert _cross_edges(global_load_graph()) == []
        assert global_sync_links()["applied"] == 1
        assert len(_cross_edges(global_load_graph())) == 1


# ── inference ────────────────────────────────────────────────────────────────

def _infer_graph(pairs):
    nodes = []
    for repo, nid, label in pairs:
        nodes.append({
            "id": f"{repo}::{nid}", "label": label, "repo": repo,
            "local_id": nid, "source_file": f"src/{nid}.py", "file_type": "code",
        })
    return _make_graph(nodes)


def test_infer_matches_shared_symbol_across_repos():
    G = _infer_graph([
        ("repoA", "a1", "SessionValidator"),
        ("repoB", "b1", "SessionValidator"),
    ])
    proposals = infer_links(G)
    assert len(proposals) == 1
    assert proposals[0]["source_repo"] == "repoA"
    assert proposals[0]["target_repo"] == "repoB"
    assert proposals[0]["provenance"] == INFERRED
    assert proposals[0]["confidence_score"] == 0.75
    assert "SessionValidator" in proposals[0]["evidence"]


def test_infer_scores_route_shaped_labels_higher():
    G = _infer_graph([
        ("repoA", "a1", "/api/v1/enrollment"),
        ("repoB", "b1", "/api/v1/enrollment"),
    ])
    assert infer_links(G)[0]["confidence_score"] == 0.95


def test_infer_skips_generic_and_short_labels():
    G = _infer_graph([
        ("repoA", "a1", "handler"), ("repoB", "b1", "handler"),
        ("repoA", "a2", "run"), ("repoB", "b2", "run"),
    ])
    assert infer_links(G) == []


def test_infer_skips_external_library_nodes():
    """Nodes without a source_file are external packages that global_add already
    deduplicates into one shared node — matching them re-links what is linked."""
    G = _make_graph([
        {"id": "repoA::x", "label": "RequestsSession", "repo": "repoA", "local_id": "x"},
        {"id": "repoB::y", "label": "RequestsSession", "repo": "repoB", "local_id": "y"},
    ])
    assert infer_links(G) == []


def test_infer_respects_max_fanout():
    G = _infer_graph([
        ("repoA", "a1", "SessionValidator"),
        ("repoB", "b1", "SessionValidator"),
        ("repoC", "c1", "SessionValidator"),
    ])
    assert len(infer_links(G, max_fanout=3)) == 3   # every pair among three repos
    assert infer_links(G, max_fanout=2) == []       # too common to be a dependency


def test_infer_can_be_scoped_to_named_repos():
    G = _infer_graph([
        ("repoA", "a1", "SessionValidator"),
        ("repoB", "b1", "SessionValidator"),
        ("repoC", "c1", "SessionValidator"),
    ])
    proposals = infer_links(G, repos=["repoA", "repoB"])
    assert len(proposals) == 1


def test_infer_is_stable_across_runs():
    G = _infer_graph([
        ("repoB", "b1", "SessionValidator"),
        ("repoA", "a1", "SessionValidator"),
    ])
    assert infer_links(G) == infer_links(G)


def test_workspace_is_discoverable_from_main_help(capsys, monkeypatch):
    """A feature absent from `graphify --help` does not exist: nothing — human or agent —
    reading the top-level help would learn that cross-repo links are available at all."""
    import sys as _sys

    from graphify.__main__ import main

    monkeypatch.setattr(_sys, "argv", ["graphify", "--help"])
    main()
    captured = capsys.readouterr().out
    assert "workspace <cmd>" in captured, "`workspace` missing from `graphify --help`"
    for sub in ("link", "infer", "sync", "status"):
        assert sub in captured, f"workspace subcommand {sub!r} missing from help text"


def test_workspace_usage_examples_use_neutral_placeholders():
    """Usage-string examples are the easiest place for a real project name to reach a public
    repo — they get written from whatever the author had in working memory. Allowlist the
    example repo tags rather than denylisting known-bad ones, so the guard also catches the
    name nobody thought to add to a list (and so the list itself carries no real names)."""
    import re

    from graphify.workspace_cli import _USAGE

    endpoints = re.findall(r"['\"]([\w.-]+)::([\w.-]+)['\"]", _USAGE)
    assert endpoints, "the usage string should carry at least one example endpoint"
    placeholders = {"repo", "repoa", "repob", "mobile", "api", "web", "app", "svc", "worker"}
    for repo, _node in endpoints:
        assert repo.lower() in placeholders, (
            f"example repo tag {repo!r} is not a neutral placeholder; use one of "
            f"{sorted(placeholders)} so no real project name ships in a public fork"
        )
