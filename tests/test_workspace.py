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


def test_infer_skips_ubiquitous_filenames_as_labels():
    """Every repo has a package.json. It clears the length guard and the dotted-name
    guard, so without a filename guard scaffolding scored 0.85 as a shared namespace."""
    G = _infer_graph([
        ("repoA", "a1", "package.json"), ("repoB", "b1", "package.json"),
        ("repoA", "a2", "pyproject.toml"), ("repoB", "b2", "pyproject.toml"),
        ("repoA", "a3", "Dockerfile"), ("repoB", "b3", "Dockerfile"),
    ])
    assert infer_links(G) == []


def test_infer_reads_nothing_without_repo_roots(tmp_path):
    """The evidence signals are the only thing that touches a filesystem, and they are
    reachable only through repo_roots. A caller with no checkouts keeps the old behaviour."""
    G = _infer_graph([("repoA", "a1", "SessionValidator"), ("repoB", "b1", "SessionValidator")])
    with patch("graphify.workspace_signals.collect_repo_evidence") as scan:
        assert len(infer_links(G)) == 1
    assert scan.call_count == 0


# ── inference from concrete shared evidence ──────────────────────────────────

def _checkout(tmp_path, name, files):
    """Write a fake repo checkout. `files` maps repo-relative path -> contents."""
    root = tmp_path / name
    for rel, body in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    return root


def _evidence_graph(*repo_files):
    """A global graph with one node per file, mirroring what extraction produces.

    Each entry is `(repo_tag, [repo-relative source files])`.
    """
    nodes = []
    for repo, files in repo_files:
        for i, rel in enumerate(files):
            nodes.append({
                "id": f"{repo}::n{i}", "label": rel.rsplit("/", 1)[-1], "repo": repo,
                "local_id": f"n{i}", "source_file": rel, "file_type": "code",
            })
    return _make_graph(nodes)


def _by_evidence(proposals, needle):
    return [p for p in proposals if needle in p["evidence"]]


def test_infer_links_declared_package_dependency(tmp_path):
    """The strongest signal available: one repo names the other's published package in
    its own manifest. That is a declared reference, not a name coincidence."""
    api = _checkout(tmp_path, "api", {
        "package.json": '{"name": "@acme/api-core", "version": "2.1.0"}',
    })
    web = _checkout(tmp_path, "web", {
        "package.json": '{"name": "@acme/web", "dependencies": {"@acme/api-core": "2.1.0"}}',
    })
    G = _evidence_graph(("api", ["package.json"]), ("web", ["package.json"]))

    proposals = infer_links(G, repo_roots={"api": api, "web": web})
    assert len(proposals) == 1
    assert proposals[0]["source_repo"] == "web", "the dependent repo is the source"
    assert proposals[0]["target_repo"] == "api"
    assert proposals[0]["confidence_score"] == 0.95
    assert proposals[0]["provenance"] == INFERRED
    assert "@acme/api-core" in proposals[0]["evidence"]
    assert "package.json" in proposals[0]["evidence"], "evidence must name where it was seen"


def test_infer_reads_dependencies_from_pyproject_and_go_mod(tmp_path):
    svc = _checkout(tmp_path, "svc", {"go.mod": "module github.com/acme/ledger-svc\n"})
    tool = _checkout(tmp_path, "tool", {
        "go.mod": "module github.com/acme/opstool\n\nrequire (\n"
                  "\tgithub.com/acme/ledger-svc v1.4.0\n)\n",
    })
    G = _evidence_graph(("svc", ["go.mod"]), ("tool", ["go.mod"]))

    proposals = infer_links(G, repo_roots={"svc": svc, "tool": tool})
    assert [p["source_repo"] for p in proposals] == ["tool"]
    assert proposals[0]["target_repo"] == "svc"


def test_infer_ignores_a_generic_package_name(tmp_path):
    """A repo whose package is called `client` matching another repo's `client`
    dependency is as likely to be the public package of that name."""
    a = _checkout(tmp_path, "a", {"package.json": '{"name": "client"}'})
    b = _checkout(tmp_path, "b", {"package.json": '{"name": "b", "dependencies": {"client": "1"}}'})
    G = _evidence_graph(("a", ["package.json"]), ("b", ["package.json"]))

    assert infer_links(G, repo_roots={"a": a, "b": b}) == []


def test_infer_matches_a_shared_route_literal(tmp_path):
    """The case label matching cannot reach: the client assembles the URL at runtime and
    the two sides name their handlers differently."""
    api = _checkout(tmp_path, "api", {
        "src/routes.py": 'app.add_url_rule("/v1/enrollment/status", view_func=StatusView)\n',
    })
    web = _checkout(tmp_path, "web", {
        "src/net.ts": 'const r = await fetch(`${base}/v1/enrollment/status`);\n',
    })
    G = _evidence_graph(("api", ["src/routes.py"]), ("web", ["src/net.ts"]))

    proposals = infer_links(G, repo_roots={"api": api, "web": web}, scan_source=True)
    hits = _by_evidence(proposals, "/v1/enrollment/status")
    assert len(hits) == 1
    assert hits[0]["confidence_score"] == 0.95
    assert hits[0]["source"] == "n0" and hits[0]["target"] == "n0"
    assert "src/routes.py" in hits[0]["evidence"] and "src/net.ts" in hits[0]["evidence"]


def test_infer_normalizes_route_parameters_across_frameworks(tmp_path):
    """`:id`, `{id}` and `<int:id>` are the same hole in the same route."""
    api = _checkout(tmp_path, "api", {"h.py": '@app.get("/v2/accounts/<int:account_id>")\n'})
    web = _checkout(tmp_path, "web", {"c.ts": 'get("/v2/accounts/:accountId")\n'})
    G = _evidence_graph(("api", ["h.py"]), ("web", ["c.ts"]))

    hits = _by_evidence(infer_links(G, repo_roots={"api": api, "web": web}, scan_source=True),
                        "/v2/accounts/{}")
    assert len(hits) == 1


def test_infer_skips_trivial_and_filesystem_paths(tmp_path):
    """`/health` in two services is an ops convention; `/usr/bin/env` is not a route."""
    a = _checkout(tmp_path, "a", {
        "s.py": 'ROUTES = ["/health", "/api", "/", "/usr/bin/env", "/static/main.css", '
                '"/api/v1", "/api/v1/health"]\n',
    })
    b = _checkout(tmp_path, "b", {
        "t.py": 'ROUTES = ["/health", "/api", "/", "/usr/bin/env", "/static/main.css", '
                '"/api/v1", "/api/v1/health"]\n',
    })
    G = _evidence_graph(("a", ["s.py"]), ("b", ["t.py"]))

    assert infer_links(G, repo_roots={"a": a, "b": b}, scan_source=True) == []


def test_infer_matches_a_shared_environment_variable(tmp_path):
    api = _checkout(tmp_path, "api", {"cfg.py": 'KEY = os.environ["LEDGER_SERVICE_API_KEY"]\n'})
    web = _checkout(tmp_path, "web", {"cfg.ts": 'const k = process.env.LEDGER_SERVICE_API_KEY;\n'})
    G = _evidence_graph(("api", ["cfg.py"]), ("web", ["cfg.ts"]))

    hits = _by_evidence(infer_links(G, repo_roots={"api": api, "web": web}, scan_source=True),
                        "LEDGER_SERVICE_API_KEY")
    assert len(hits) == 1
    assert hits[0]["confidence_score"] == 0.85, "three-part name is specific enough to be strong"


def test_infer_scores_a_two_part_environment_variable_lower(tmp_path):
    """`REDIS_URL` in two repos is worth proposing and is not worth 0.85 — plenty of
    unrelated services set it."""
    a = _checkout(tmp_path, "a", {"cfg.py": 'U = os.getenv("REDIS_URL")\n'})
    b = _checkout(tmp_path, "b", {"cfg.rb": 'u = ENV["REDIS_URL"]\n'})
    G = _evidence_graph(("a", ["cfg.py"]), ("b", ["cfg.rb"]))

    hits = _by_evidence(infer_links(G, repo_roots={"a": a, "b": b}, scan_source=True), "REDIS_URL")
    assert len(hits) == 1
    assert hits[0]["confidence_score"] == 0.75


def test_infer_skips_ubiquitous_environment_variables(tmp_path):
    a = _checkout(tmp_path, "a", {
        ".env": "PATH=/usr/bin\nHOME=/root\nNODE_ENV=production\nAWS_REGION=us-east-1\n"
                "LOG_LEVEL=debug\nPORT=8080\n",
    })
    b = _checkout(tmp_path, "b", {
        ".env": "PATH=/usr/bin\nHOME=/root\nNODE_ENV=production\nAWS_REGION=us-east-1\n"
                "LOG_LEVEL=debug\nPORT=8080\n",
    })
    G = _evidence_graph(("a", [".env"]), ("b", [".env"]))

    assert infer_links(G, repo_roots={"a": a, "b": b}, scan_source=True) == []


def test_infer_matches_a_shared_graphql_operation(tmp_path):
    api = _checkout(tmp_path, "api", {
        "ops.graphql": "query EnrollmentStatusByAccount($id: ID!) { enrollment(id: $id) { s } }\n",
    })
    web = _checkout(tmp_path, "web", {
        "q.ts": "const Q = gql`query EnrollmentStatusByAccount($id: ID!) { enrollment { s } }`;\n",
    })
    G = _evidence_graph(("api", ["ops.graphql"]), ("web", ["q.ts"]))

    hits = _by_evidence(infer_links(G, repo_roots={"api": api, "web": web}, scan_source=True),
                        "EnrollmentStatusByAccount")
    assert len(hits) == 1
    assert hits[0]["confidence_score"] == 0.85


def test_infer_skips_generic_graphql_operation_names(tmp_path):
    a = _checkout(tmp_path, "a", {"a.graphql": "query Settings { x }\nmutation Update { y }\n"})
    b = _checkout(tmp_path, "b", {"b.graphql": "query Settings { x }\nmutation Update { y }\n"})
    G = _evidence_graph(("a", ["a.graphql"]), ("b", ["b.graphql"]))

    assert infer_links(G, repo_roots={"a": a, "b": b}, scan_source=True) == []


def test_manifests_are_read_without_scan_source_but_literals_are_not(tmp_path):
    """Reading every source file is the expensive half, so it is opt-in. Manifests are a
    fixed handful of filenames and are always read."""
    api = _checkout(tmp_path, "api", {
        "package.json": '{"name": "@acme/api-core"}',
        "r.py": 'route("/v1/enrollment/status")\n',
    })
    web = _checkout(tmp_path, "web", {
        "package.json": '{"name": "@acme/web", "dependencies": {"@acme/api-core": "1"}}',
        "c.ts": 'fetch("/v1/enrollment/status")\n',
    })
    G = _evidence_graph(("api", ["package.json", "r.py"]), ("web", ["package.json", "c.ts"]))
    roots = {"api": api, "web": web}

    cheap = infer_links(G, repo_roots=roots)
    assert len(_by_evidence(cheap, "@acme/api-core")) == 1
    assert _by_evidence(cheap, "/v1/enrollment/status") == []

    full = infer_links(G, repo_roots=roots, scan_source=True)
    assert len(_by_evidence(full, "/v1/enrollment/status")) == 1


def test_evidence_signals_respect_max_fanout(tmp_path):
    """A route in every repo is a shared framework convention, not a dependency."""
    roots = {}
    for tag in ("a", "b", "c"):
        roots[tag] = _checkout(tmp_path, tag, {"s.py": 'route("/v1/enrollment/status")\n'})
    G = _evidence_graph(*[(tag, ["s.py"]) for tag in roots])

    assert len(infer_links(G, repo_roots=roots, scan_source=True, max_fanout=3)) == 3
    assert infer_links(G, repo_roots=roots, scan_source=True, max_fanout=2) == []


def test_evidence_from_a_nested_repo_does_not_link_it_to_its_parent(tmp_path):
    """In a monorepo one registered repo sits inside another. Walking into it would find
    every one of its tokens in the outer repo too and link the two on all of them."""
    outer = _checkout(tmp_path, "outer", {
        "top.py": "x = 1\n",
        "packages/inner/s.py": 'route("/v1/enrollment/status")\n',
    })
    inner = outer / "packages" / "inner"
    # The outer repo's own graph covers the nested tree, so a proposal would resolve.
    G = _evidence_graph(("outer", ["top.py", "packages/inner/s.py"]), ("inner", ["s.py"]))

    assert infer_links(G, repo_roots={"outer": outer, "inner": inner}, scan_source=True) == []


def test_evidence_proposal_is_dropped_for_a_repo_absent_from_the_graph(tmp_path):
    """An endpoint that resolves to nothing would sit pending for ever and tell the
    reader nothing, so a token in a repo the graph does not cover is not proposed."""
    a = _checkout(tmp_path, "a", {"s.py": 'route("/v1/enrollment/status")\n'})
    b = _checkout(tmp_path, "b", {"t.py": 'fetch("/v1/enrollment/status")\n'})
    # repoB is registered but has no nodes at all in the graph.
    G = _evidence_graph(("a", ["s.py"]))

    assert infer_links(G, repo_roots={"a": a, "b": b}, scan_source=True) == []


def test_evidence_proposal_is_dropped_when_no_node_sits_near_the_token(tmp_path):
    """The graph covers repoB, but not the subtree the token was found in. Anchoring to
    an unrelated file elsewhere would put the link on a node that has nothing to do with
    the evidence."""
    a = _checkout(tmp_path, "a", {"s.py": 'route("/v1/enrollment/status")\n'})
    b = _checkout(tmp_path, "b", {"deep/nested/t.py": 'fetch("/v1/enrollment/status")\n'})
    G = _evidence_graph(("a", ["s.py"]), ("b", ["unrelated/other.py"]))

    assert infer_links(G, repo_roots={"a": a, "b": b}, scan_source=True) == []


def test_a_label_match_and_a_route_match_merge_at_the_stronger_score(tmp_path):
    """Label proposals are generated before the file signals, so a merge that trusted
    arrival order would report the pair at the label's 0.75."""
    api = _checkout(tmp_path, "api", {"gateway.py": 'route("/v1/enrollment/status")\n'})
    web = _checkout(tmp_path, "web", {"gateway.ts": 'fetch("/v1/enrollment/status")\n'})
    G = _make_graph([
        {"id": "api::n0", "label": "EnrollmentGateway", "repo": "api", "local_id": "n0",
         "source_file": "gateway.py", "file_type": "code"},
        {"id": "web::n0", "label": "EnrollmentGateway", "repo": "web", "local_id": "n0",
         "source_file": "gateway.ts", "file_type": "code"},
    ])

    proposals = infer_links(G, repo_roots={"api": api, "web": web}, scan_source=True)
    assert len(proposals) == 1
    assert proposals[0]["confidence_score"] == 0.95
    assert proposals[0]["evidence"].startswith("shared route literal"), (
        "the strongest evidence leads; the name coincidence is the footnote"
    )
    assert "EnrollmentGateway" in proposals[0]["evidence"]


def test_evidence_anchors_to_a_nearby_node_when_the_manifest_is_not_indexed(tmp_path):
    """Extraction does not always emit a node for package.json. A package-level fact is
    still true of the package, so it anchors to the shallowest node beside it."""
    api = _checkout(tmp_path, "api", {"package.json": '{"name": "@acme/api-core"}'})
    web = _checkout(tmp_path, "web", {
        "package.json": '{"name": "@acme/web", "dependencies": {"@acme/api-core": "1"}}',
    })
    G = _evidence_graph(("api", ["src/deep/nested/handler.py", "src/app.py"]),
                        ("web", ["src/client.ts"]))

    proposals = infer_links(G, repo_roots={"api": api, "web": web})
    assert len(proposals) == 1
    assert proposals[0]["target"] == "n1", "src/app.py is shallower than the nested handler"


def test_two_signals_about_the_same_pair_merge_into_one_link(tmp_path):
    """workspace_link keys on the five identity fields, so two proposals with the same
    endpoints would have the last one silently overwrite the first."""
    api = _checkout(tmp_path, "api", {
        "s.py": 'route("/v1/enrollment/status")\nK = os.environ["LEDGER_SERVICE_API_KEY"]\n',
    })
    web = _checkout(tmp_path, "web", {
        "c.ts": 'fetch("/v1/enrollment/status")\nconst k = process.env.LEDGER_SERVICE_API_KEY;\n',
    })
    G = _evidence_graph(("api", ["s.py"]), ("web", ["c.ts"]))

    proposals = infer_links(G, repo_roots={"api": api, "web": web}, scan_source=True)
    assert len(proposals) == 1
    assert proposals[0]["confidence_score"] == 0.95, "the strongest signal governs the score"
    assert "/v1/enrollment/status" in proposals[0]["evidence"]
    assert "LEDGER_SERVICE_API_KEY" in proposals[0]["evidence"], "every signal is reported"


def test_evidence_inference_is_stable_across_runs(tmp_path):
    api = _checkout(tmp_path, "api", {
        "package.json": '{"name": "@acme/api-core"}',
        "b.py": 'route("/v1/enrollment/status")\n',
        "a.py": 'route("/v1/enrollment/status")\nK = os.environ["LEDGER_SERVICE_API_KEY"]\n',
    })
    web = _checkout(tmp_path, "web", {
        "package.json": '{"name": "@acme/web", "dependencies": {"@acme/api-core": "1"}}',
        "c.ts": 'fetch("/v1/enrollment/status")\nconst k = process.env.LEDGER_SERVICE_API_KEY;\n',
    })
    roots = {"api": api, "web": web}
    G = _evidence_graph(("api", ["package.json", "a.py", "b.py"]),
                        ("web", ["package.json", "c.ts"]))

    first = infer_links(G, repo_roots=roots, scan_source=True)
    assert first, "the fixture should produce something to compare"
    assert first == infer_links(G, repo_roots=roots, scan_source=True)


def test_recorded_evidence_proposal_round_trips_through_the_manifest(tmp_path):
    """The whole point of a proposal is that --apply can record it and sync can resolve
    it. An endpoint spelled as a prefixed id instead of a local one would go pending."""
    from graphify.workspace import record_proposals

    with _sandbox(tmp_path):
        api = _checkout(tmp_path, "api", {"package.json": '{"name": "@acme/api-core"}'})
        web = _checkout(tmp_path, "web", {
            "package.json": '{"name": "@acme/web", "dependencies": {"@acme/api-core": "1"}}',
        })
        G = _evidence_graph(("api", ["package.json"]), ("web", ["package.json"]))

        proposals = infer_links(G, repo_roots={"api": api, "web": web})
        assert record_proposals(proposals) == 1

        result = apply_links(G)
        assert result["applied"] == 1
        assert result["pending"] == []
        attrs = G.edges["web::n0", "api::n0"]
        assert attrs["confidence"] == "INFERRED"
        assert attrs["link_provenance"] == INFERRED
        assert attrs["confidence_score"] == 0.95
        assert "@acme/api-core" in attrs["evidence"]


# ── resolving checkout roots from the global manifest ────────────────────────

def test_repo_roots_come_from_the_graphify_out_grandparent(tmp_path):
    from graphify.global_graph import global_add
    from graphify.workspace import repo_roots_from_manifest

    with _sandbox(tmp_path):
        checkout = tmp_path / "somerepo"
        (checkout / "graphify-out").mkdir(parents=True)
        graph_file = checkout / "graphify-out" / "graph.json"
        _graph_to_json(_make_graph([_node("a1", "ApiClient")]), graph_file)
        global_add(graph_file, "repoA")

        assert repo_roots_from_manifest() == {"repoA": checkout}
        assert repo_roots_from_manifest(["nobody"]) == {}


def test_repo_roots_skip_a_checkout_that_moved(tmp_path):
    """Inference is best effort: a repo whose tree is gone costs recall, not an error."""
    from graphify.global_graph import global_add
    from graphify.workspace import repo_roots_from_manifest

    with _sandbox(tmp_path):
        checkout = tmp_path / "gone"
        (checkout / "graphify-out").mkdir(parents=True)
        graph_file = checkout / "graphify-out" / "graph.json"
        _graph_to_json(_make_graph([_node("a1", "ApiClient")]), graph_file)
        global_add(graph_file, "repoA")

        import shutil
        shutil.rmtree(checkout)
        assert repo_roots_from_manifest() == {}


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


# ── --source-root ────────────────────────────────────────────────────────────

def test_manifest_roots_point_at_the_output_dir_when_extract_wrote_out_of_tree(tmp_path):
    """The failure --source-root exists for. `extract --out` puts graph.json beside the
    output dir, not the checkout, so the manifest-derived root is a real directory that
    simply contains no source — which means --scan-source scans the wrong tree and finds
    nothing, with no warning, because a root *did* resolve."""
    from graphify.workspace import repo_roots_from_manifest

    checkout = tmp_path / "repos" / "api"
    (checkout / "src").mkdir(parents=True)
    (checkout / "src" / "handler.py").write_text("class GraphqlHandler: pass", encoding="utf-8")
    out_dir = tmp_path / "graphs" / "api" / "graphify-out"
    out_dir.mkdir(parents=True)
    (out_dir / "graph.json").write_text("{}", encoding="utf-8")

    with _sandbox(tmp_path):
        with patch("graphify.global_graph.global_list", return_value={
            "api": {"source_path": str(out_dir / "graph.json")},
        }):
            roots = repo_roots_from_manifest()
            assert roots["api"] == out_dir.parent, "manifest resolves to the output dir"
            assert roots["api"] != checkout
            assert not list(roots["api"].rglob("*.py")), (
                "the wrongly-resolved root holds no source, so the scan silently yields "
                "nothing rather than failing"
            )


def test_roots_under_maps_tags_to_checkouts_and_reports_the_missing(tmp_path):
    from graphify.workspace import roots_under

    base = tmp_path / "repos"
    (base / "api").mkdir(parents=True)
    (base / "web").mkdir(parents=True)

    with patch("graphify.global_graph.global_list", return_value={
        "api": {}, "web": {}, "gone": {},
    }):
        roots, missing = roots_under(base)
        assert roots == {"api": base / "api", "web": base / "web"}
        assert missing == ["gone"], "a tag with no checkout is reported, not dropped"


def test_roots_under_honours_the_repos_filter(tmp_path):
    from graphify.workspace import roots_under

    base = tmp_path / "repos"
    (base / "api").mkdir(parents=True)
    (base / "web").mkdir(parents=True)

    with patch("graphify.global_graph.global_list", return_value={"api": {}, "web": {}}):
        roots, missing = roots_under(base, repos=["api"])
        assert set(roots) == {"api"}
        assert missing == []
