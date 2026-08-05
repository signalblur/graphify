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
    # Filenames every repo has. These reach the label matcher as node labels and clear
    # the length and dot-shape guards, so `package.json` in two repos used to score 0.85
    # as a "shared namespaced identifier" — a dependency invented out of scaffolding.
    "package.json", "package-lock.json", "tsconfig.json", "pyproject.toml", "setup.py",
    "setup.cfg", "requirements.txt", "cargo.toml", "go.mod", "gemfile", "composer.json",
    "dockerfile", "docker-compose.yml", "docker-compose.yaml", "makefile", "readme.md",
    "license", "changelog.md", "index.js", "index.ts", "index.tsx", "main.py",
    "__init__.py", "conftest.py", "constants", "exceptions", "middleware",
})

#: A label shorter than this carries too little signal to link repos on.
_MIN_INFER_LABEL_LEN = 6


def is_generic_label(label: str) -> bool:
    """Whether a name is too common to carry meaning across a repo boundary.

    Public because :mod:`graphify.workspace_signals` needs the same judgement about a
    package name or a GraphQL operation name, and two copies of this list would drift.
    """
    return str(label).casefold() in _GENERIC_LABELS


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
    return not is_generic_label(label)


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


def _label_proposals(G: nx.Graph, repos, relation: str, max_fanout: int) -> list:
    """Propose links from label agreement between first-party nodes.

    Only nodes with a ``source_file`` are considered: nodes without one are external
    libraries, which ``global_add`` already deduplicates into shared nodes, so matching
    on them would re-link what is linked and drown the real signal.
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
    for label, repo_nodes in sorted(by_label.items()):
        if len(repo_nodes) < 2 or len(repo_nodes) > max_fanout:
            continue
        score, evidence = _score_for(label)
        # One link per distinct repo pair, direction fixed by sort order so repeated
        # runs propose the identical set rather than mirror images of it.
        for src, tgt in _repo_pairs(sorted(repo_nodes.items())):
            proposals.append(_proposal(
                src[0], G.nodes[src[1]].get("local_id", src[1]),
                tgt[0], G.nodes[tgt[1]].get("local_id", tgt[1]),
                relation, score, evidence,
            ))
    return proposals


def _repo_pairs(ordered: list) -> list:
    """Every distinct pair from a repo-sorted list, lower repo first."""
    return [(ordered[i], other) for i in range(len(ordered)) for other in ordered[i + 1:]]


def _proposal(src_repo, src, tgt_repo, tgt, relation, score, evidence) -> dict:
    return {
        "source_repo": src_repo,
        "source": src,
        "target_repo": tgt_repo,
        "target": tgt,
        "relation": relation,
        "provenance": INFERRED,
        "confidence_score": score,
        "evidence": evidence,
    }


def infer_links(
    G: nx.Graph,
    *,
    repos: "list[str] | None" = None,
    relation: str = DEFAULT_RELATION,
    max_fanout: int = 4,
    repo_roots: "dict | None" = None,
    scan_source: bool = False,
) -> list:
    """Propose cross-repo links from label agreement and from shared on-disk evidence.

    Label agreement matches *names*, which is weak on its own: it cannot see an HTTP call
    whose URL is assembled at runtime and it will match two unrelated classes that happen
    to share a name. ``repo_roots`` (``{repo_tag: checkout_path}``, from
    :func:`repo_roots_from_manifest`) turns on the evidence signals, which key on a token
    a human can go and grep for — a declared package dependency, a shared route literal,
    a shared environment variable, a shared GraphQL operation. Without it no file is read
    and only label agreement runs, so a caller that has no checkouts is unaffected.

    ``scan_source`` gates the expensive half. Manifests are cheap and are always read when
    roots are given; reading every source file for literals is opt-in.

    ``max_fanout`` caps how many repos a single token may join. A name appearing in a
    dozen repos is a convention, not a dependency, and linking it would connect
    everything to everything.

    Proposals are returned, not saved. The caller decides what to record.
    """
    proposals = _label_proposals(G, repos, relation, max_fanout)
    if repo_roots:
        proposals += _evidence_proposals(
            G, repos=repos, relation=relation, max_fanout=max_fanout,
            repo_roots=repo_roots, scan_source=scan_source,
        )
    merged = _merge_proposals(proposals)
    merged.sort(key=lambda p: (
        -p["confidence_score"], p["source_repo"], p["target_repo"], p["source"], p["target"]
    ))
    return merged


def _merge_proposals(proposals: list) -> list:
    """Collapse proposals that would write the same manifest link into one.

    Two signals agreeing about the same pair of nodes is the best case, not a duplicate:
    :func:`workspace_link` keys on those five fields, so leaving them separate would have
    the last one silently overwrite the rest. The merged link keeps the strongest score
    and reports every piece of evidence behind it.
    """
    grouped: dict = {}
    for proposal in proposals:
        grouped.setdefault(_link_identity(proposal), []).append(proposal)

    merged: list = []
    for group in grouped.values():
        # Strongest first, so the score is the best evidence's and the reader sees that
        # evidence first. Taken explicitly rather than from arrival order: label matches
        # are generated before the file signals, so the weakest would otherwise lead.
        group.sort(key=lambda p: (-p["confidence_score"], p["evidence"]))
        best = dict(group[0])
        best["confidence_score"] = max(p["confidence_score"] for p in group)
        if len(group) > 1:
            parts = [p["evidence"] for p in group[:3]]
            extra = "" if len(group) <= 3 else f" (+{len(group) - 3} more)"
            best["evidence"] = "; ".join(parts) + extra
        merged.append(best)
    return merged


# ── evidence signals: tokens two repos actually share on disk ─────────────────

def roots_under(base, repos=None):
    """Resolve each registered repo tag to ``base/<tag>``.

    Returns ``(roots, missing)``. Used by ``--source-root``, which exists because the
    manifest derives a checkout from where that repo's ``graph.json`` sits — wrong, and
    wrong silently, whenever ``extract --out`` wrote the graph outside the tree it
    describes. ``missing`` is reported rather than dropped: a tag with no checkout under
    ``base`` is usually a typo in the path, not a repo that legitimately has no source.
    """
    from graphify.global_graph import global_list

    roots, missing = {}, []
    for tag in global_list():
        if repos and tag not in repos:
            continue
        candidate = Path(base) / tag
        if candidate.is_dir():
            roots[tag] = candidate
        else:
            missing.append(tag)
    return roots, sorted(missing)


def repo_roots_from_manifest(repos: "list[str] | None" = None) -> dict:
    """Map each registered repo tag to its checkout root.

    The global manifest records ``source_path`` — the path to each repo's
    ``graphify-out/graph.json`` — so the checkout is that file's grandparent. A repo whose
    checkout has moved or been deleted is left out rather than reported: inference is
    best-effort, and a missing tree only costs recall.
    """
    from graphify.global_graph import global_list
    from graphify.paths import GRAPHIFY_OUT_NAME

    roots: dict = {}
    for tag, info in global_list().items():
        if repos and tag not in repos:
            continue
        source_path = info.get("source_path")
        if not source_path:
            continue
        graph_file = Path(source_path)
        parent = graph_file.parent
        root = parent.parent if parent.name == GRAPHIFY_OUT_NAME else parent
        if root.is_dir():
            roots[tag] = root
    return roots


def _normalize_rel(path: str) -> str:
    """Repo-relative path in the one spelling both sides can compare.

    Only a leading ``./`` comes off — ``lstrip("./")`` would eat the dot of a real
    ``.env``/``.config`` path and stop it matching the scanner's spelling.
    """
    cleaned = str(path).replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def _repo_file_index(G: nx.Graph, repos) -> dict:
    """``{repo: {relative_source_file: repo-local node id}}``, one node per file.

    A file holds many symbols and a shared token belongs to the file, not to any one of
    them, so the pick must be deterministic: a node whose label names the file wins,
    otherwise the lowest node id. Repeated runs then propose the identical endpoints.
    Values are repo-local ids because that is the spelling the manifest stores.
    """
    buckets: dict = {}
    for node, data in G.nodes(data=True):
        repo = data.get("repo")
        source_file = data.get("source_file")
        if not repo or not source_file:
            continue
        if repos and repo not in repos:
            continue
        buckets.setdefault(repo, {}).setdefault(_normalize_rel(source_file), []).append(node)

    index: dict = {}
    for repo, files in buckets.items():
        index[repo] = {rel: _representative(G, rel, nodes) for rel, nodes in files.items()}
    return index


def _representative(G: nx.Graph, rel: str, nodes: list) -> str:
    name = rel.rsplit("/", 1)[-1].casefold()
    stem = name.rsplit(".", 1)[0]
    chosen = min(nodes, key=lambda n: (
        0 if str(G.nodes[n].get("label", "")).casefold() in (name, stem) else 1, str(n)
    ))
    return G.nodes[chosen].get("local_id", chosen)


def _anchor_node(files: dict, rel: str) -> "str | None":
    """The repo-local node id a token found in ``rel`` should hang off.

    Exact file first. Failing that — a ``package.json`` the extractor never indexed, say —
    the shallowest node under the same directory, because a package-level fact is still
    true of the package. ``None`` when the repo has no node anywhere near it, in which
    case the proposal is dropped: an endpoint that cannot resolve would sit pending for
    ever and tell the reader nothing.
    """
    if rel in files:
        return files[rel]
    prefix = rel.rsplit("/", 1)[0] + "/" if "/" in rel else ""
    candidates = [r for r in files if r.startswith(prefix)]
    if not candidates:
        return None
    return files[min(candidates, key=lambda r: (r.count("/"), len(r), r))]


def _evidence_score(kind: str, token: str) -> "tuple[float, str]":
    """Rubric score and description for one shared token.

    A route literal is a named cross-boundary reference: both repos spell the same
    endpoint. A GraphQL operation is a strong functional alignment. An environment
    variable is strong when it is specific enough to name a system
    (``SEARCH_SERVICE_API_KEY``) and only reasonable at two components (``REDIS_URL``),
    which plenty of unrelated services also set.
    """
    if kind == "route":
        return _SCORE_NAMED_REFERENCE, f"shared route literal {token!r}"
    if kind == "graphql":
        return _SCORE_STRONG, f"shared GraphQL operation {token!r}"
    score = _SCORE_STRONG if token.count("_") >= 2 else _SCORE_REASONABLE
    return score, f"shared environment variable {token!r}"


def _evidence_proposals(
    G: nx.Graph, *, repos, relation: str, max_fanout: int, repo_roots: dict, scan_source: bool
) -> list:
    """Read each repo's checkout and propose links from what two of them share."""
    from graphify.workspace_signals import collect_repo_evidence

    index = _repo_file_index(G, repos)
    evidence: dict = {}
    for repo, root in sorted(repo_roots.items()):
        if (repos and repo not in repos) or repo not in index:
            continue  # a repo with no nodes in the graph has nothing to anchor a link to
        others = [other for tag, other in repo_roots.items() if tag != repo]
        try:
            evidence[repo] = collect_repo_evidence(
                Path(root), scan_source=scan_source, exclude_roots=others
            )
        except OSError as exc:
            print(f"[graphify workspace] could not scan {repo} at {root}: {exc}", file=sys.stderr)

    return (_dependency_proposals(index, evidence, relation)
            + _shared_token_proposals(index, evidence, relation, max_fanout))


def _dependency_proposals(index: dict, evidence: dict, relation: str) -> list:
    """One repo declaring a dependency on another's published package.

    The only directional signal here, and the strongest: the dependent repo *names* the
    other's package in its own manifest, so the link is a declared reference rather than
    a coincidence. Ordered pairs, since depending is not symmetric.
    """
    proposals: list = []
    for dependent, dep_data in sorted(evidence.items()):
        for provider, prov_data in sorted(evidence.items()):
            if dependent == provider:
                continue
            shared = sorted(set(dep_data["dependencies"]) & set(prov_data["packages"]))
            for name in shared:
                dep_file = dep_data["dependencies"][name]
                pub_file = prov_data["packages"][name]
                src = _anchor_node(index[dependent], dep_file)
                tgt = _anchor_node(index[provider], pub_file)
                if src is None or tgt is None:
                    continue
                proposals.append(_proposal(
                    dependent, src, provider, tgt, relation, _SCORE_NAMED_REFERENCE,
                    f"{dependent} declares a dependency on package {name!r} in {dep_file}; "
                    f"{provider} publishes it in {pub_file}",
                ))
    return proposals


def _shared_token_proposals(index: dict, evidence: dict, relation: str, max_fanout: int) -> list:
    """Route literals, environment variables and GraphQL operations seen in two repos."""
    proposals: list = []
    for kind in ("route", "env", "graphql"):
        by_token: dict = {}
        for repo, data in sorted(evidence.items()):
            for token, rel in data["tokens"].get(kind, {}).items():
                by_token.setdefault(token, {})[repo] = rel
        for token, repo_files in sorted(by_token.items()):
            if not 2 <= len(repo_files) <= max_fanout:
                continue
            score, described = _evidence_score(kind, token)
            for (src_repo, src_rel), (tgt_repo, tgt_rel) in _repo_pairs(sorted(repo_files.items())):
                src = _anchor_node(index[src_repo], src_rel)
                tgt = _anchor_node(index[tgt_repo], tgt_rel)
                if src is None or tgt is None:
                    continue
                proposals.append(_proposal(
                    src_repo, src, tgt_repo, tgt, relation, score,
                    f"{described} — {src_repo} {src_rel}, {tgt_repo} {tgt_rel}",
                ))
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
