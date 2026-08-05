"""Multi-project workspace: durable cross-repo edges over the global graph.

``graphify global add`` composes many project graphs into ``~/.graphify/global-graph.json``
with per-repo node prefixes, but the only thing that ever links two repos there is
deduplication of shared *external* library nodes. Two services that talk over HTTP,
GraphQL, or a message bus stay disconnected islands, so "what breaks if I change this"
stops at the repo boundary.

This module adds the missing edges and — critically — makes them survive. ``global_add``
re-adds a repo by way of :func:`graphify.build.prune_repo_from_graph`, which calls
``Graph.remove_nodes_from``; that drops the nodes *and every edge incident to them*. Any
cross-repo edge written straight into the global graph is therefore destroyed the next
time either endpoint's repo is re-added. So links live here, in a sidecar manifest, and
are re-applied after every add.

Two provenance classes, kept apart on purpose:

``DECLARED``
    You asserted it. Stamped ``confidence: "EXTRACTED"``, score 1.0.
``INFERRED``
    A heuristic proposed it. Stamped ``confidence: "INFERRED"`` with a score from the
    rubric in the extraction spec, plus an ``evidence`` string saying why.

Both are filterable, so a review that cannot tolerate a guess can run declared-only.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx

_GRAPHIFY_DIR = Path.home() / ".graphify"
_WORKSPACE_FILE = _GRAPHIFY_DIR / "workspace.json"

DECLARED = "DECLARED"
INFERRED = "INFERRED"

#: Default edge relation. Must stay inside
#: :data:`graphify.affected.DEFAULT_AFFECTED_RELATIONS` or ``graphify affected`` walks
#: right past every cross-repo edge unless the caller passes ``--relation``.
DEFAULT_RELATION = "uses"

#: Confidence scores for inferred links, taken from the discrete rubric the extraction
#: spec gives semantic subagents. Reusing those exact values keeps a heuristic edge
#: comparable to an LLM-proposed one instead of introducing a second scale.
_SCORE_NAMED_REFERENCE = 0.95
_SCORE_STRONG = 0.85
_SCORE_REASONABLE = 0.75

#: Labels too common to mean anything across repo boundaries. A ``main`` in one repo and
#: a ``main`` in another are not evidence of a dependency.
_GENERIC_LABELS = frozenset({
    "main", "index", "init", "setup", "config", "settings", "utils", "util", "helpers",
    "helper", "common", "core", "base", "app", "client", "server", "handler", "handlers",
    "router", "routes", "route", "model", "models", "schema", "schemas", "types", "type",
    "test", "tests", "run", "start", "stop", "get", "set", "list", "create", "update",
    "delete", "read", "write", "parse", "format", "build", "make", "new", "default",
    "error", "errors", "logger", "log", "data", "value", "result", "response", "request",
})

#: A label shorter than this carries too little signal to link repos on.
_MIN_INFER_LABEL_LEN = 6


class WorkspaceError(RuntimeError):
    """Raised when a link cannot be recorded or resolved."""


# ── manifest io ───────────────────────────────────────────────────────────────

def _empty_workspace() -> dict:
    return {"version": 1, "links": []}


def _load_workspace() -> dict:
    """Read the workspace manifest, preserving a corrupt one instead of wiping it."""
    if not _WORKSPACE_FILE.exists():
        return _empty_workspace()
    try:
        data = json.loads(_WORKSPACE_FILE.read_text(encoding="utf-8"))
    except Exception as exc:
        # Mirrors global_graph's manifest handling: a parse error must not silently
        # delete every link the user declared.
        stamp = int(datetime.now(timezone.utc).timestamp())
        backup = _WORKSPACE_FILE.with_suffix(f"{_WORKSPACE_FILE.suffix}.corrupt.{stamp}")
        try:
            _WORKSPACE_FILE.rename(backup)
            print(
                f"[graphify workspace] manifest at {_WORKSPACE_FILE} failed to parse "
                f"({exc}); moved to {backup} and starting fresh. Restore from the backup "
                f"if this was unexpected.",
                file=sys.stderr,
            )
        except Exception as rename_exc:
            print(
                f"[graphify workspace] manifest at {_WORKSPACE_FILE} failed to parse "
                f"({exc}) and could not be backed up ({rename_exc}). Starting fresh.",
                file=sys.stderr,
            )
        return _empty_workspace()
    if not isinstance(data, dict) or not isinstance(data.get("links"), list):
        raise WorkspaceError(
            f"{_WORKSPACE_FILE} is valid JSON but not a workspace manifest "
            f"(expected an object with a 'links' array). Move it aside and re-run."
        )
    return data


def _save_workspace(ws: dict) -> None:
    _GRAPHIFY_DIR.mkdir(parents=True, exist_ok=True)
    from graphify.paths import write_json_atomic

    write_json_atomic(_WORKSPACE_FILE, ws, indent=2)


def workspace_path() -> Path:
    """Absolute path of the workspace manifest."""
    return _WORKSPACE_FILE


def _link_identity(link: dict) -> tuple:
    """Identity of a link for dedup. Relation is included so the same pair of endpoints
    can carry both a ``calls`` and a ``deploys`` edge."""
    return (
        link.get("source_repo", ""),
        link.get("source", ""),
        link.get("target_repo", ""),
        link.get("target", ""),
        link.get("relation", ""),
    )


# ── declaring links ───────────────────────────────────────────────────────────

def workspace_link(
    source_repo: str,
    source: str,
    target_repo: str,
    target: str,
    *,
    relation: str = DEFAULT_RELATION,
    provenance: str = DECLARED,
    confidence_score: "float | None" = None,
    evidence: str = "",
) -> dict:
    """Record a cross-repo link in the manifest.

    Nothing is resolved against the graph here: you may declare the topology of a system
    before every repo has been built, and each link activates on the first
    :func:`apply_links` where both endpoints exist.

    Returns the stored link dict. Re-declaring an identical link updates it in place.
    """
    if source_repo == target_repo:
        raise WorkspaceError(
            f"source and target repo are both '{source_repo}' — a cross-repo link needs "
            f"two different repos. Intra-repo edges come from extraction."
        )
    if provenance not in (DECLARED, INFERRED):
        raise WorkspaceError(f"provenance must be {DECLARED} or {INFERRED}, got {provenance!r}")

    if confidence_score is None:
        confidence_score = 1.0 if provenance == DECLARED else _SCORE_REASONABLE

    link = {
        "source_repo": source_repo,
        "source": source,
        "target_repo": target_repo,
        "target": target,
        "relation": relation,
        "provenance": provenance,
        "confidence_score": float(confidence_score),
        "evidence": evidence or ("declared by user" if provenance == DECLARED else ""),
        "added_at": datetime.now(timezone.utc).isoformat(),
    }

    ws = _load_workspace()
    identity = _link_identity(link)
    for i, existing in enumerate(ws["links"]):
        if _link_identity(existing) == identity:
            ws["links"][i] = link
            _save_workspace(ws)
            return link
    ws["links"].append(link)
    _save_workspace(ws)
    return link


def workspace_unlink(
    source_repo: str,
    source: str,
    target_repo: str,
    target: str,
    *,
    relation: "str | None" = None,
) -> int:
    """Drop matching links from the manifest. ``relation=None`` drops every relation
    between the two endpoints. Returns the number removed."""
    ws = _load_workspace()
    before = len(ws["links"])
    ws["links"] = [
        link
        for link in ws["links"]
        if not (
            link.get("source_repo") == source_repo
            and link.get("source") == source
            and link.get("target_repo") == target_repo
            and link.get("target") == target
            and (relation is None or link.get("relation") == relation)
        )
    ]
    removed = before - len(ws["links"])
    if removed:
        _save_workspace(ws)
    return removed


def workspace_drop_repo(repo_tag: str) -> int:
    """Drop every link touching ``repo_tag``. Called when a repo leaves the workspace so
    the manifest cannot accumulate links to graphs that no longer exist."""
    ws = _load_workspace()
    before = len(ws["links"])
    ws["links"] = [
        link
        for link in ws["links"]
        if link.get("source_repo") != repo_tag and link.get("target_repo") != repo_tag
    ]
    removed = before - len(ws["links"])
    if removed:
        _save_workspace(ws)
    return removed


def workspace_list(*, provenance: "str | None" = None) -> list:
    """Every recorded link, optionally filtered to one provenance class."""
    links = _load_workspace()["links"]
    if provenance is None:
        return list(links)
    return [link for link in links if link.get("provenance") == provenance]


# ── resolving endpoints against the global graph ──────────────────────────────

def _repo_nodes(G: nx.Graph, repo_tag: str) -> dict:
    """Nodes belonging to ``repo_tag``, keyed by node id."""
    return {n: d for n, d in G.nodes(data=True) if d.get("repo") == repo_tag}


def resolve_endpoint(G: nx.Graph, repo_tag: str, spec: str) -> str:
    """Resolve ``spec`` to a node id inside ``repo_tag``.

    Accepts, in order of precedence: the fully prefixed global id, the repo-local node
    id, an exact label, then a case-insensitive label. Raises :class:`LookupError` when
    nothing matches and :class:`WorkspaceError` when the match is ambiguous, because
    silently picking one of several candidates would fabricate a dependency.
    """
    prefixed = f"{repo_tag}::{spec}"
    if prefixed in G:
        return prefixed
    if spec in G and G.nodes[spec].get("repo") == repo_tag:
        return spec

    nodes = _repo_nodes(G, repo_tag)
    if not nodes:
        raise LookupError(f"repo '{repo_tag}' has no nodes in the global graph")

    by_local = [n for n, d in nodes.items() if d.get("local_id") == spec]
    if len(by_local) == 1:
        return by_local[0]

    exact = [n for n, d in nodes.items() if d.get("label") == spec]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise WorkspaceError(_ambiguous_message(repo_tag, spec, exact, nodes))

    folded = spec.casefold()
    loose = [n for n, d in nodes.items() if str(d.get("label", "")).casefold() == folded]
    if len(loose) == 1:
        return loose[0]
    if len(loose) > 1:
        raise WorkspaceError(_ambiguous_message(repo_tag, spec, loose, nodes))

    raise LookupError(f"no node matching '{spec}' in repo '{repo_tag}'")


def _ambiguous_message(repo_tag: str, spec: str, matches: list, nodes: dict) -> str:
    shown = ", ".join(
        f"{n} ({nodes[n].get('source_file', '?')})" for n in sorted(matches)[:5]
    )
    more = "" if len(matches) <= 5 else f" (+{len(matches) - 5} more)"
    return (
        f"'{spec}' is ambiguous in repo '{repo_tag}': {len(matches)} nodes match — "
        f"{shown}{more}. Use the exact node id to disambiguate."
    )


# ── applying links to the graph ───────────────────────────────────────────────

def _edge_attrs(link: dict, src: str, tgt: str) -> dict:
    """Edge payload for a link, inside the schema the rest of graphify validates.

    ``_src``/``_tgt`` carry the direction. The global graph is stored undirected, so
    networkx is free to serialize an edge in either orientation — and readers that force
    ``directed=True`` (affected, query, path) would then read a reversed dependency.
    graphify's answer to that is these markers (#2309); a cross-repo edge needs them for
    the same reason every extracted edge does.
    """
    inferred = link.get("provenance") == INFERRED
    return {
        "_src": src,
        "_tgt": tgt,
        "relation": link.get("relation", DEFAULT_RELATION),
        # VALID_CONFIDENCES is {EXTRACTED, INFERRED, AMBIGUOUS}; a declared link is an
        # asserted fact, so it takes EXTRACTED. The finer DECLARED/INFERRED distinction
        # rides alongside in link_provenance rather than widening a validated enum.
        "confidence": "INFERRED" if inferred else "EXTRACTED",
        "confidence_score": float(link.get("confidence_score", 1.0)),
        "weight": 1.0,
        "cross_repo": True,
        "link_provenance": link.get("provenance", DECLARED),
        "evidence": link.get("evidence", ""),
        "source_file": None,
    }


def apply_links(G: nx.Graph, *, declared_only: bool = False) -> dict:
    """Add every applicable link to ``G`` in place.

    Idempotent: an edge that is already present is overwritten with the same payload.
    Links whose endpoints are not both present are reported as ``pending`` rather than
    raising, so a topology can be declared before all its repos are built.

    Returns ``{"applied": int, "pending": [...], "ambiguous": [...]}``.
    """
    links = workspace_list(provenance=DECLARED) if declared_only else workspace_list()
    applied = 0
    pending: list = []
    ambiguous: list = []

    for link in links:
        try:
            src = resolve_endpoint(G, link["source_repo"], link["source"])
            tgt = resolve_endpoint(G, link["target_repo"], link["target"])
        except LookupError as exc:
            pending.append({"link": link, "reason": str(exc)})
            continue
        except WorkspaceError as exc:
            ambiguous.append({"link": link, "reason": str(exc)})
            continue
        if src == tgt:
            ambiguous.append({"link": link, "reason": "source and target resolved to the same node"})
            continue
        G.add_edge(src, tgt, **_edge_attrs(link, src, tgt))
        applied += 1

    return {"applied": applied, "pending": pending, "ambiguous": ambiguous}


# ── inference ─────────────────────────────────────────────────────────────────

def _inferable_label(label: str) -> bool:
    """Whether a label carries enough signal to link two repos on."""
    if not label or len(label) < _MIN_INFER_LABEL_LEN:
        return False
    return label.casefold() not in _GENERIC_LABELS


def _score_for(label: str) -> "tuple[float, str]":
    """Score and evidence for a label matched across repos.

    A route-shaped label (contains ``/``) is a named cross-boundary reference — the
    strongest signal available without reading the code. A dotted or namespaced label is
    strong. A bare identifier match is only a reasonable inference.
    """
    if "/" in label:
        return _SCORE_NAMED_REFERENCE, f"shared route-shaped identifier {label!r}"
    if "." in label or "::" in label:
        return _SCORE_STRONG, f"shared namespaced identifier {label!r}"
    return _SCORE_REASONABLE, f"identical symbol name {label!r} in both repos"


def infer_links(
    G: nx.Graph,
    *,
    repos: "list[str] | None" = None,
    relation: str = DEFAULT_RELATION,
    max_fanout: int = 4,
) -> list:
    """Propose cross-repo links from label agreement between first-party nodes.

    Only nodes with a ``source_file`` are considered: nodes without one are external
    libraries, which ``global_add`` already deduplicates into shared nodes, so matching
    on them would re-link what is linked and drown the real signal.

    ``max_fanout`` caps how many repos a single label may join. A label appearing in a
    dozen repos is a naming convention, not a dependency, and linking it would connect
    everything to everything.

    Proposals are returned, not saved. The caller decides what to record.
    """
    by_label: dict = {}
    for node, data in G.nodes(data=True):
        repo = data.get("repo")
        label = str(data.get("label", ""))
        if not repo or not data.get("source_file") or not _inferable_label(label):
            continue
        if repos and repo not in repos:
            continue
        by_label.setdefault(label, {}).setdefault(repo, node)

    proposals: list = []
    for label, repo_nodes in by_label.items():
        if len(repo_nodes) < 2 or len(repo_nodes) > max_fanout:
            continue
        score, evidence = _score_for(label)
        ordered = sorted(repo_nodes.items())
        # One link per distinct repo pair, direction fixed by sort order so repeated
        # runs propose the identical set rather than mirror images of it.
        for i, (src_repo, src_node) in enumerate(ordered):
            for tgt_repo, tgt_node in ordered[i + 1:]:
                proposals.append({
                    "source_repo": src_repo,
                    "source": G.nodes[src_node].get("local_id", src_node),
                    "target_repo": tgt_repo,
                    "target": G.nodes[tgt_node].get("local_id", tgt_node),
                    "relation": relation,
                    "provenance": INFERRED,
                    "confidence_score": score,
                    "evidence": evidence,
                })
    proposals.sort(key=lambda p: (-p["confidence_score"], p["source_repo"], p["target_repo"]))
    return proposals


def record_proposals(proposals: list) -> int:
    """Persist inferred proposals to the manifest. Returns how many were written."""
    written = 0
    for proposal in proposals:
        workspace_link(
            proposal["source_repo"],
            proposal["source"],
            proposal["target_repo"],
            proposal["target"],
            relation=proposal["relation"],
            provenance=INFERRED,
            confidence_score=proposal["confidence_score"],
            evidence=proposal["evidence"],
        )
        written += 1
    return written
