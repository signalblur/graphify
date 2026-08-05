# graphify reference: multi-project workspace

Load this when the user is working across several repositories at once — searching all of
them together, or asking what a change in one repo does to another.

## The model

Two files, in `~/.graphify/`:

| File | What it holds |
|---|---|
| `global-graph.json` | Every registered project's graph, node ids prefixed `<repo-tag>::<local-id>` |
| `workspace.json` | Cross-repo links you declared or accepted, with provenance and evidence |

They are separate on purpose. `graphify global add` rebuilds a repo's slice of the global
graph by pruning its nodes first, and pruning a node drops every edge attached to it — so a
cross-repo edge stored only in the graph would be destroyed on the next re-add. Links live
in the manifest and are re-applied automatically after every add.

## Flow

```bash
# 1. Build each repo's own graph (normal graphify run, or the headless CLI)
graphify extract ~/code/app        # -> ~/code/app/graphify-out/graph.json
graphify extract ~/code/api

# 2. Register each one in the workspace
graphify global add ~/code/app/graphify-out/graph.json --as app
graphify global add ~/code/api/graphify-out/graph.json --as api

# 3. Declare what connects them
graphify workspace link "app::ApiClient" "api::GraphqlHandler" \
  --relation calls --evidence "mobile client posts to the /v1/graphql action"

# 4. Ask questions across the whole thing
graphify query "how does the app authenticate against the api" \
  --graph ~/.graphify/global-graph.json
graphify affected "ApiClient" --graph ~/.graphify/global-graph.json --depth 3
```

`graphify workspace status` prints the projects, the link counts, and anything unresolved.

## Endpoint syntax

`repo::node`, split on the first `::`. The node part accepts, in precedence order: the full
prefixed id, the repo-local node id, an exact label, then a case-insensitive label.

An endpoint that matches several nodes is rejected rather than guessed — picking one would
fabricate a dependency. Use the exact node id to disambiguate; the error lists candidates.

An endpoint whose repo is not registered yet is **pending**, not an error. You can declare a
system's whole topology before every repo is built, and each link activates on the first
sync where both ends exist.

## Provenance — keep the two classes apart

| Class | Edge stamp | Means |
|---|---|---|
| `DECLARED` | `confidence: EXTRACTED`, score 1.0 | A human asserted this link |
| `INFERRED` | `confidence: INFERRED`, score from the rubric | A heuristic proposed it |

Every cross-repo edge also carries `cross_repo: true`, `link_provenance`, and an `evidence`
string. When reporting a cross-repo path, say which class each hop is. An inferred edge
presented as established fact is the main way this feature can mislead.

`graphify workspace sync --declared-only` rebuilds using declared links alone — use it when
the answer has to be defensible and a guess is worse than a gap.

## Inference and its limits

`graphify workspace infer` proposes links where the same label appears in more than one
repo. It prints proposals and saves nothing; `--apply` records them as INFERRED.

Scoring follows the extraction spec's discrete rubric:

| Score | Signal |
|---|---|
| 0.95 | Route-shaped label (contains `/`) matching across repos |
| 0.85 | Namespaced label (contains `.` or `::`) |
| 0.75 | Bare identical symbol name |

What it deliberately does not do:

- **External libraries are skipped.** Nodes with no `source_file` are third-party packages,
  which `global add` already deduplicates into one shared node. Matching them would re-link
  what is already linked and bury the real signal.
- **Generic and short labels are skipped** (`main`, `handler`, `config`, anything under six
  characters). Two repos both having a `run` is not a dependency.
- **`--max-fanout` (default 4) caps how many repos one label may join.** A name appearing in
  a dozen repos is a naming convention; linking it would connect everything to everything.

It matches names, not behaviour. It cannot see an HTTP call whose URL is assembled at
runtime, and it will happily match two unrelated classes that share a name. Treat output as
a list of things to check, not findings.

## Commands

```
graphify workspace status                      projects, link counts, unresolved
graphify workspace link <a> <b> [--relation R] [--evidence E]
graphify workspace unlink <a> <b> [--relation R]
graphify workspace list [--declared|--inferred]
graphify workspace infer [--repos a,b] [--relation R] [--max-fanout N] [--apply]
graphify workspace sync [--declared-only]
graphify workspace path
```

`link` applies to the graph immediately. `unlink` only edits the manifest — follow it with
`sync` to rebuild. `graphify global remove <tag>` drops that repo's links too, so the
manifest cannot accumulate assertions about graphs that left the workspace.

## Relations

The default relation is `uses`. Any relation works, but `graphify affected` only traverses
the set in `DEFAULT_AFFECTED_RELATIONS` (`calls`, `imports`, `references`, `uses`,
`inherits`, `implements`, and similar). A cross-repo edge given a relation outside that set
is invisible to impact analysis unless the caller passes `--relation`.
