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

`graphify workspace infer` proposes links from two kinds of signal. It prints proposals and
saves nothing; `--apply` records them as INFERRED.

**Name agreement** — the same label in more than one repo. Cheap, and weak: it matches
names, not behaviour, and will happily match two unrelated classes that share a name.

**Shared evidence** — a token both repos actually contain, read from their checkouts. The
global manifest records each repo's `source_path`, so the checkout is that file's
grandparent; a repo whose tree has moved is skipped. Package manifests are read whenever the
checkouts resolve. `--scan-source` adds the expensive half: reading source files for shared
literals.

That grandparent rule is wrong whenever the graph was written outside the tree it
describes — `graphify extract <repo> --out <elsewhere>`, which is what you do to keep a
checkout pristine. The derived root is then the *output* directory: a directory that
exists and contains no source, so the scan finds nothing and no warning fires. Pass
`--source-root DIR` to state the layout instead — each repo's checkout is `DIR/<tag>`,
and any tag with no directory there is named in a warning rather than skipped silently.

```bash
graphify workspace infer --scan-source --source-root ~/work/repos
```

Scoring follows the extraction spec's discrete rubric:

| Score | Signal | Needs |
|---|---|---|
| 0.95 | One repo declares a dependency on another's published package | manifests |
| 0.95 | Shared route literal (`/v1/enrollment/status`) | `--scan-source` |
| 0.95 | Route-shaped label (contains `/`) matching across repos | — |
| 0.85 | Shared GraphQL operation name (`query GetEnrollment`) | `--scan-source` |
| 0.85 | Shared environment variable, three parts or more (`LEDGER_SVC_API_KEY`) | `--scan-source` |
| 0.85 | Namespaced label (contains `.` or `::`) | — |
| 0.75 | Shared environment variable, two parts (`REDIS_URL`) | `--scan-source` |
| 0.75 | Bare identical symbol name | — |

Two signals about the same pair of nodes merge into one link at the stronger score, with
every piece of evidence reported — they are corroboration, not duplicates.

`package.json`, `pyproject.toml`, `go.mod` and `Cargo.toml` are parsed for the name a repo
publishes and the names it depends on. That is the only directional signal: the dependent
repo is the link's source. Routes normalize their path parameters, so an Express `:id`, a
FastAPI `{id}` and a Flask `<int:id>` all match, and a URL assembled at runtime
(`` `${base}/v1/orders` ``) is caught alongside a plain literal.

What it deliberately does not do:

- **External libraries are skipped.** Nodes with no `source_file` are third-party packages,
  which `global add` already deduplicates into one shared node. Matching them would re-link
  what is already linked and bury the real signal.
- **Generic and short labels are skipped** (`main`, `handler`, `config`, anything under six
  characters), along with the filenames every repo has (`package.json`, `Dockerfile`).
- **Ubiquitous tokens are skipped.** `PATH`, `HOME`, `NODE_ENV`, `AWS_REGION` and the rest of
  the OS/CI set are not contracts. Nor is `/`, `/api`, `/health`, `/api/v1`, a filesystem
  path like `/usr/bin/env`, or an asset URL. An env var must carry an underscore and eight
  characters; a route must have two segments and something left after `api`/`v1` come off.
- **A nested repo is walked around.** In a monorepo one registered repo sits inside another;
  without that guard every token in the inner repo appears in the outer one too.
- **A proposal that cannot anchor to a real node is dropped**, rather than left to sit
  pending for ever.
- **CI config is skipped** (`.github`, `.gitlab`, `.circleci`). Two repos sharing a build
  secret name share an employer, not a contract.
- **`--max-fanout` (default 4) caps how many repos one token may join.** A name appearing in
  a dozen repos is a convention; linking it would connect everything to everything.

Reading is bounded: vendor and build trees are pruned, only known source extensions are
read, and per-file (256 KB), per-repo (3000 files) and total-byte budgets cap the work.

Treat output as a list of things to check, not findings. A shared route says the two repos
name the same endpoint — not which one calls which, and not that either is reachable. The
sharpest remaining false positive is a repo whose published package name collides with a
public one the other repo genuinely installs from the registry; the evidence names both
manifest files, so check them before believing a 0.95.

## Commands

```
graphify workspace status                      projects, link counts, unresolved
graphify workspace link <a> <b> [--relation R] [--evidence E]
graphify workspace unlink <a> <b> [--relation R]
graphify workspace list [--declared|--inferred]
graphify workspace infer [--repos a,b] [--relation R] [--max-fanout N] [--scan-source]
                         [--source-root DIR] [--apply]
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
