"""Argument parsing for ``graphify workspace``.

Kept out of ``cli.py`` so the fork's footprint in that file is three lines, which is what
makes rebasing onto upstream cheap. Endpoints use the same ``repo::node`` spelling the
global graph already uses for its node ids.
"""
from __future__ import annotations

import sys
from pathlib import Path

from graphify.workspace import (
    DECLARED,
    DEFAULT_RELATION,
    INFERRED,
    WorkspaceError,
    apply_links,
    infer_links,
    record_proposals,
    repo_roots_from_manifest,
    roots_under,
    workspace_link,
    workspace_list,
    workspace_path,
    workspace_unlink,
)

_USAGE = """Usage: graphify workspace <command>

  link <repo::node> <repo::node> [--relation R] [--evidence E]
                                  declare a cross-repo dependency
  unlink <repo::node> <repo::node> [--relation R]
                                  remove declared link(s)
  list [--declared | --inferred]  show recorded links
  infer [--repos a,b] [--apply] [--relation R] [--max-fanout N] [--scan-source]
        [--source-root DIR]       propose links from shared labels, declared package
                                  dependencies, and (with --scan-source) shared route,
                                  env-var and GraphQL-operation literals.
                                  --source-root DIR finds each repo's checkout at
                                  DIR/<tag>; needed when the graphs were written
                                  outside the trees they describe (extract --out)
  sync [--declared-only]          re-apply links to the global graph
  status                          repos, link counts, and what is unresolved
  path                            print the workspace manifest path

Endpoints are 'repo::node', where node is a node id, a repo-local id, or a label:
  graphify workspace link 'mobile::ApiClient' 'api::GraphqlHandler'
"""


def _fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 1


def _split_endpoint(spec: str) -> "tuple[str, str]":
    """Split ``repo::node``. Splits on the first ``::`` so node ids may contain more."""
    if "::" not in spec:
        raise WorkspaceError(
            f"endpoint {spec!r} must be 'repo::node' (e.g. 'mobile::ApiClient')"
        )
    repo, node = spec.split("::", 1)
    if not repo or not node:
        raise WorkspaceError(f"endpoint {spec!r} has an empty repo or node part")
    return repo, node


def _opt(argv: list, name: str, default: "str | None" = None) -> "str | None":
    """Value of ``--name V`` or ``--name=V``, else ``default``."""
    for i, arg in enumerate(argv):
        if arg == name and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith(f"{name}="):
            return arg.split("=", 1)[1]
    return default


def _positionals(argv: list) -> list:
    """Positional args, skipping flags and the values they consume."""
    out: list = []
    skip = False
    for i, arg in enumerate(argv):
        if skip:
            skip = False
            continue
        if arg.startswith("--"):
            # A flag consumes the next token unless it used --flag=value form and unless
            # the next token is itself a flag (i.e. this one is a boolean switch).
            if "=" not in arg and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                skip = True
            continue
        out.append(arg)
    return out


def _cmd_link(argv: list) -> int:
    pos = _positionals(argv)
    if len(pos) != 2:
        return _fail("link takes exactly two endpoints: <repo::node> <repo::node>")
    src_repo, src = _split_endpoint(pos[0])
    tgt_repo, tgt = _split_endpoint(pos[1])
    relation = _opt(argv, "--relation", DEFAULT_RELATION)
    evidence = _opt(argv, "--evidence", "") or ""
    workspace_link(
        src_repo, src, tgt_repo, tgt, relation=relation, provenance=DECLARED, evidence=evidence
    )
    print(f"Declared: {src_repo}::{src} --[{relation}]--> {tgt_repo}::{tgt}")

    # Apply straight away: a user who declares a link expects it queryable now, not after
    # remembering to sync.
    from graphify.global_graph import global_sync_links

    result = global_sync_links()
    if result["pending"]:
        print(
            f"  {result['applied']} link(s) live in the global graph, "
            f"{len(result['pending'])} pending (endpoint repo not added yet)."
        )
    else:
        print(f"  {result['applied']} link(s) live in the global graph.")
    return 0


def _cmd_unlink(argv: list) -> int:
    pos = _positionals(argv)
    if len(pos) != 2:
        return _fail("unlink takes exactly two endpoints: <repo::node> <repo::node>")
    src_repo, src = _split_endpoint(pos[0])
    tgt_repo, tgt = _split_endpoint(pos[1])
    removed = workspace_unlink(src_repo, src, tgt_repo, tgt, relation=_opt(argv, "--relation"))
    if not removed:
        print("No matching link in the workspace manifest.")
        return 0
    print(f"Removed {removed} link(s). Run 'graphify workspace sync' to rebuild the graph.")
    return 0


def _cmd_list(argv: list) -> int:
    provenance = None
    if "--declared" in argv:
        provenance = DECLARED
    elif "--inferred" in argv:
        provenance = INFERRED
    links = workspace_list(provenance=provenance)
    if not links:
        print("No links recorded. Declare one with 'graphify workspace link'.")
        return 0
    for link in links:
        score = link.get("confidence_score", 1.0)
        print(
            f"[{link.get('provenance', '?'):8}] {score:.2f}  "
            f"{link['source_repo']}::{link['source']} "
            f"--[{link.get('relation', '?')}]--> "
            f"{link['target_repo']}::{link['target']}"
        )
        if link.get("evidence"):
            print(f"             evidence: {link['evidence']}")
    print(f"\n{len(links)} link(s). Manifest: {workspace_path()}")
    return 0


def _cmd_infer(argv: list) -> int:
    from graphify.global_graph import global_load_graph

    repos_opt = _opt(argv, "--repos")
    repos = [r.strip() for r in repos_opt.split(",") if r.strip()] if repos_opt else None
    try:
        max_fanout = int(_opt(argv, "--max-fanout", "4"))
    except ValueError:
        return _fail("--max-fanout must be an integer")

    scan_source = "--scan-source" in argv
    # Checkout roots turn on the evidence signals. Resolving them costs one manifest read;
    # without them infer falls back to label agreement alone, which is what it used to be.
    roots = repo_roots_from_manifest(repos)

    # The manifest infers a checkout from where that repo's graph.json sits, which is wrong
    # whenever `extract --out` wrote the graph outside the tree it describes — and wrong
    # *silently*, because the output directory exists and simply contains no source, so the
    # "no roots resolved" warning below never fires. --source-root states the layout
    # instead: one directory holding a checkout per repo tag.
    source_root = _opt(argv, "--source-root")
    if source_root:
        base = Path(source_root).expanduser()
        if not base.is_dir():
            return _fail(f"--source-root {source_root!r} is not a directory")
        roots, missing = roots_under(base, repos)
        if missing:
            print(
                f"warning: no checkout named {', '.join(missing)} under {base} — "
                "those repos contribute label matches only",
                file=sys.stderr,
            )

    if scan_source and not roots:
        print(
            "warning: --scan-source needs the repos' checkouts, and none of the "
            "registered source paths resolve to a directory on disk. Re-run "
            "'graphify global add' from the checkout, or drop the flag.",
            file=sys.stderr,
        )

    proposals = infer_links(
        global_load_graph(),
        repos=repos,
        relation=_opt(argv, "--relation", DEFAULT_RELATION),
        max_fanout=max_fanout,
        repo_roots=roots,
        scan_source=scan_source,
    )
    if not proposals:
        print("No cross-repo links inferred. Declare them explicitly if you know they exist.")
        if not scan_source:
            print("Add --scan-source to also match shared routes, env vars and GraphQL "
                  "operations across the repos' checkouts.")
        return 0

    for proposal in proposals:
        print(
            f"[{proposal['confidence_score']:.2f}] "
            f"{proposal['source_repo']}::{proposal['source']} --> "
            f"{proposal['target_repo']}::{proposal['target']}\n"
            f"             {proposal['evidence']}"
        )
    print(f"\n{len(proposals)} proposal(s).")

    if "--apply" not in argv:
        print("Nothing was saved. Re-run with --apply to record these as INFERRED links.")
        return 0

    written = record_proposals(proposals)
    from graphify.global_graph import global_sync_links

    result = global_sync_links()
    print(f"Recorded {written} inferred link(s); {result['applied']} live in the global graph.")
    return 0


def _cmd_sync(argv: list) -> int:
    from graphify.global_graph import global_sync_links

    result = global_sync_links(declared_only="--declared-only" in argv)
    print(f"Applied {result['applied']} link(s) to the global graph.")
    for entry in result["pending"]:
        link = entry["link"]
        print(
            f"  pending: {link['source_repo']}::{link['source']} -> "
            f"{link['target_repo']}::{link['target']} — {entry['reason']}",
            file=sys.stderr,
        )
    for entry in result["ambiguous"]:
        link = entry["link"]
        print(
            f"  ambiguous: {link['source_repo']}::{link['source']} -> "
            f"{link['target_repo']}::{link['target']} — {entry['reason']}",
            file=sys.stderr,
        )
    return 0


def _cmd_status(argv: list) -> int:
    from graphify.global_graph import global_list, global_load_graph, global_path

    repos = global_list()
    G = global_load_graph()
    links = workspace_list()
    declared = [link for link in links if link.get("provenance") == DECLARED]

    print(f"Global graph:  {global_path()}")
    print(f"Workspace:     {workspace_path()}")
    print(f"Projects:      {len(repos)}")
    for tag, info in sorted(repos.items()):
        print(f"  {tag}: {info.get('node_count', '?')} nodes")
    print(f"Links:         {len(links)} ({len(declared)} declared, "
          f"{len(links) - len(declared)} inferred)")

    # Resolve against a throwaway copy: status must never mutate the saved graph.
    result = apply_links(G.copy())
    print(f"  applied:   {result['applied']}")
    if result["pending"]:
        print(f"  pending:   {len(result['pending'])} (endpoint not in the graph yet)")
    if result["ambiguous"]:
        print(f"  ambiguous: {len(result['ambiguous'])} (endpoint matches several nodes)")

    cross = sum(1 for _, _, d in G.edges(data=True) if d.get("cross_repo"))
    print(f"Cross-repo edges in graph: {cross}")
    return 0


_COMMANDS = {
    "link": _cmd_link,
    "unlink": _cmd_unlink,
    "list": _cmd_list,
    "infer": _cmd_infer,
    "sync": _cmd_sync,
    "status": _cmd_status,
}


def run_cli(argv: list) -> int:
    """Dispatch ``graphify workspace <subcommand>``. Returns a process exit code."""
    subcmd = argv[0] if argv else ""
    if subcmd in ("", "-h", "--help", "help"):
        print(_USAGE, file=sys.stderr if not subcmd else sys.stdout)
        return 0 if subcmd else 1
    if subcmd == "path":
        print(workspace_path())
        return 0
    handler = _COMMANDS.get(subcmd)
    if handler is None:
        return _fail(f"unknown workspace command {subcmd!r}\n\n{_USAGE}")
    try:
        return handler(argv[1:])
    except WorkspaceError as exc:
        return _fail(str(exc))
    except FileNotFoundError as exc:
        return _fail(str(exc))
