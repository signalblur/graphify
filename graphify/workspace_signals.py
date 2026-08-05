"""Concrete cross-repo evidence, gathered from what two repos actually share on disk.

Label agreement (``workspace._label_proposals``) matches *names*. It cannot see an HTTP
call whose URL is assembled at runtime, it misses a service that talks to another over
GraphQL when the symbol names differ, and it happily matches two unrelated classes that
happen to share a name. This module supplies the missing half: tokens that only appear in
two repos because the two repos genuinely share a contract.

Four signals, each keyed on a token a human can go and grep for:

``packages`` / ``dependencies``
    What a repo publishes, and what it declares a dependency on. One repo naming
    another's published package is a *declared* reference — the strongest evidence here,
    and the only one that carries a direction.
``route``
    URL path literals. Path parameters are normalized (``:id`` / ``{id}`` / ``<int:id>``
    all become ``{}``) so an Express client and a FastAPI server match on the same route.
``env``
    Environment variable names, from code accessors and from ``.env`` / compose /
    Dockerfile / shell interpolation.
``graphql``
    Named GraphQL operations (``query GetEnrollment {``).

Everything is bounded: the walk prunes vendor and build trees, only known source
extensions are read, and per-file and per-repo byte budgets cap the total work. Reading a
repo is opt-in at the caller (``graphify workspace infer --scan-source``) precisely
because it is the expensive half.

The guards matter more than the signals. A false cross-repo edge is worse than a missing
one — it invents a dependency a reviewer then reasons from — so every extractor here
throws away anything ubiquitous (``PATH``, ``/health``, ``/api``) before it can become a
proposal.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

#: Read budget for one repo. A repo is a checkout, not a corpus: these are generous for
#: real source trees and still bound the worst case (a vendored monorepo) to seconds.
_MAX_FILES_PER_REPO = 3000
_MAX_FILE_BYTES = 256_000          # a bigger file is a bundle or a fixture, not a contract
_MAX_TOTAL_BYTES_PER_REPO = 48_000_000

#: Directory names never worth walking into. Deliberately a local list rather than an
#: import of ``detect._SKIP_DIRS``: this fork keeps its footprint on upstream files small
#: so rebases stay cheap, and the needs here are narrower (skip vendored and generated
#: trees, nothing more).
_SKIP_DIRS = frozenset({
    ".git", ".hg", ".svn", "node_modules", "vendor", "bower_components", "__pycache__",
    ".venv", "venv", ".tox", ".nox", "site-packages", "dist", "build", "target",
    "out", ".next", ".nuxt", ".svelte-kit", ".turbo", ".angular", ".gradle", "Pods",
    ".terraform", ".serverless", ".idea", ".vscode", ".cache", ".parcel-cache",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", "coverage", "htmlcov", "graphify-out",
    ".graphify", ".worktrees", "__snapshots__", "storybook-static",
    # CI config names build secrets and runner variables, which every repo in an org
    # shares. That is a shared employer, not a shared contract.
    ".github", ".gitlab", ".circleci",
})

#: Extensions worth reading for shared literals. Anything else is data, binary, or noise.
_SOURCE_SUFFIXES = frozenset({
    ".py", ".pyi", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts",
    ".go", ".rs", ".rb", ".java", ".kt", ".kts", ".cs", ".php", ".swift", ".scala",
    ".ex", ".exs", ".erl", ".dart", ".graphql", ".gql", ".proto",
    ".yml", ".yaml", ".toml", ".tf", ".hcl", ".sh", ".bash", ".env", ".conf", ".ini",
})

#: Filenames read even without a matching suffix — the config files that carry the
#: env-var and service contracts.
_SOURCE_FILENAMES = frozenset({
    "dockerfile", "makefile", "procfile", ".env", ".env.example", ".env.sample",
    ".env.template", ".env.local", ".env.defaults",
})

#: Package manifests, mapped to the parser that reads name + declared dependencies.
_MANIFEST_FILENAMES = frozenset({"package.json", "pyproject.toml", "go.mod", "cargo.toml"})

#: Files whose *unquoted* ``NAME=`` / ``$NAME`` lines are environment variables. In a
#: ``.py`` or ``.ts`` file the same shape is an ordinary constant assignment, so the
#: assignment and interpolation patterns are restricted to these.
_ENV_FILE_SUFFIXES = frozenset({".env", ".sh", ".bash", ".yml", ".yaml"})


# ── token extraction ──────────────────────────────────────────────────────────

_ROUTE_LITERAL_RE = re.compile(r"""["'`](/[^"'`\s\\]{2,200})["'`]""")
_URL_LITERAL_RE = re.compile(r"""["'`]https?://[^"'`\s/]+(/[^"'`\s?#\\]{2,200})""")

#: A route assembled at runtime — ``` `${base}/v1/orders` ``` or ``f"{host}/v1/orders"``.
#: The path begins after the interpolation, so the plain-literal pattern never sees it,
#: and a URL built this way is the exact case label matching cannot reach.
_INTERPOLATED_ROUTE_RE = re.compile(r"""\}(/[^"'`\s\\]{2,200})["'`]""")

#: ``:id`` (Express/Rails), ``{id}`` and ``{id:path}`` (FastAPI/OpenAPI), ``<int:id>``
#: (Flask/Django), ``$id`` / ``${id}`` (template literals), ``%s`` (printf assembly) and
#: a bare ``*`` all name the same hole in the same route.
_ROUTE_PARAM_RE = re.compile(
    r"^(?::[A-Za-z_][\w-]*|\{[^}]*\}|<[^>]*>|\$\{?[A-Za-z_]\w*\}?|%[sdv]|\*+)$"
)

_ENV_ACCESS_RE = re.compile(
    r"""(?:process\.env|import\.meta\.env|os\.environ|os\.getenv|System\.getenv
         |environ|getenv|Getenv|env::var|ENV)
        \s*(?:\.\s*(?:get|fetch|var)\s*)?
        (?:\[\s*|\(\s*|\.)
        ["'`]?([A-Z][A-Z0-9_]{3,63})\b""",
    re.VERBOSE,
)
_ENV_INTERP_RE = re.compile(r"\$\{?([A-Z][A-Z0-9_]{3,63})\b")
#: ``FOO=bar``, ``export FOO=``, Dockerfile ``ENV FOO=``, and compose's list form
#: ``- FOO=bar`` under an ``environment:`` key.
_ENV_ASSIGN_RE = re.compile(
    r"^\s*(?:-\s+)?(?:export\s+|ENV\s+|ARG\s+)?([A-Z][A-Z0-9_]{3,63})\s*[=:]", re.MULTILINE
)

_GQL_OPERATION_RE = re.compile(
    r"\b(?:query|mutation|subscription)\s+([A-Za-z][A-Za-z0-9_]{5,63})\s*[({@]"
)

#: A leading segment that makes the string a filesystem path, not a URL route.
_FS_ROOT_SEGMENTS = frozenset({
    "usr", "bin", "sbin", "etc", "var", "tmp", "dev", "proc", "sys", "opt", "home",
    "users", "mnt", "media", "root", "lib", "lib64", "private", "applications",
    "library", "volumes", "srv", "run", "boot", "windows", "program files",
})

#: A route that is *only* this, once namespace prefixes are discounted, is infrastructure
#: rather than a shared contract. Guarded this way rather than by suffix: ``/api/status``
#: is an ops endpoint, but ``/v1/enrollment/status`` is a real one that happens to end in
#: the same word, and rejecting it would lose exactly the links this is for.
_TRIVIAL_ROUTE_TAILS = frozenset({
    "health", "healthz", "healthcheck", "health-check", "ping", "status", "ready",
    "readyz", "readiness", "live", "livez", "liveness", "metrics", "version", "info",
    "ok", "up", "favicon.ico", "robots.txt", "index.html", "swagger", "openapi.json",
})

#: Segments that namespace a route without identifying it. ``/api/v1/orders`` and
#: ``/orders`` name the same contract as far as specificity goes.
_ROUTE_PREFIX_SEGMENTS = frozenset({"api", "apis", "rest", "internal", "public", "gateway"})
_VERSION_SEGMENT_RE = re.compile(r"^v\d+[a-z0-9]*$", re.IGNORECASE)

#: Whole routes that are namespace prefixes, not endpoints.
_TRIVIAL_ROUTES = frozenset({
    "/api/v1", "/api/v2", "/api/v3", "/v1/api", "/api/graphql", "/api/rest",
    "/static/{}", "/assets/{}", "/public/{}", "/api/{}", "/{}", "/{}/{}",
})

#: Asset extensions: two repos referencing ``/static/app.css`` share a build convention.
_ASSET_SUFFIXES = (
    ".js", ".jsx", ".ts", ".tsx", ".css", ".scss", ".sass", ".less", ".map", ".html",
    ".htm", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".webp", ".woff", ".woff2",
    ".ttf", ".eot", ".mp4", ".webm", ".pdf", ".zip", ".gz", ".md", ".txt", ".lock",
    ".py", ".rb", ".go", ".java", ".php", ".sh",
)

#: Environment variables every process has or every CI runner sets. Two repos reading
#: ``PATH`` is not a shared contract; it is POSIX.
_UBIQUITOUS_ENV_VARS = frozenset({
    "PATH", "HOME", "USER", "USERNAME", "LOGNAME", "SHELL", "SHLVL", "PWD", "OLDPWD",
    "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TMPDIR", "TEMP", "EDITOR", "PAGER",
    "HOSTNAME", "DISPLAY", "TIMEZONE", "LOG_LEVEL", "LOGLEVEL", "DEBUG_MODE",
    "NODE_ENV", "NODE_PATH", "NODE_OPTIONS", "NODE_TLS_REJECT_UNAUTHORIZED",
    "PYTHONPATH", "PYTHONUNBUFFERED", "PYTHONDONTWRITEBYTECODE", "PYTHONHASHSEED",
    "VIRTUAL_ENV", "CONDA_PREFIX", "GOPATH", "GOROOT", "GOFLAGS", "JAVA_HOME",
    "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "CLASSPATH", "MAVEN_OPTS", "GRADLE_OPTS",
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY", "REQUESTS_CA_BUNDLE",
    "SSL_CERT_FILE", "CURL_CA_BUNDLE", "APP_ENV", "APP_NAME", "APP_URL", "BASE_URL",
    "ENVIRONMENT", "RAILS_ENV", "FLASK_ENV", "DJANGO_SETTINGS_MODULE",
    "GITHUB_TOKEN", "GITHUB_ACTIONS", "GITHUB_SHA", "GITHUB_REF", "GITHUB_WORKSPACE",
    "GITHUB_REPOSITORY", "GITHUB_EVENT_NAME", "GITHUB_OUTPUT", "RUNNER_OS",
    "CI_COMMIT_SHA", "BUILD_NUMBER", "AWS_REGION", "AWS_DEFAULT_REGION",
    "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE",
    "GOOGLE_APPLICATION_CREDENTIALS", "GOOGLE_CLOUD_PROJECT", "AZURE_SUBSCRIPTION_ID",
})

#: A shared token shorter than this is a coincidence, whatever its shape.
_MIN_ENV_NAME_LEN = 8
_MIN_GQL_NAME_LEN = 8


def _route_token(raw: str) -> "str | None":
    """Normalize a URL path literal, or return ``None`` if it is not a shareable route.

    Rejects filesystem paths, asset URLs, regex fragments, and anything that collapses to
    fewer than two segments — ``/graphql`` alone is too common to link repos on, while
    ``/v1/graphql`` is a contract.
    """
    path = raw.split("?", 1)[0].split("#", 1)[0].rstrip("/")
    if not path.startswith("/") or len(path) < 4 or any(c in path for c in " ^|()+"):
        return None
    segments = path.split("/")[1:]
    if not _route_segments_are_specific(segments):
        return None
    token = "/" + "/".join("{}" if _ROUTE_PARAM_RE.match(s) else s for s in segments)
    if token in _TRIVIAL_ROUTES or token.replace("{}", "").strip("/") == "":
        return None
    return token


def _route_segments_are_specific(segments: list) -> bool:
    """Whether a split path is a route at all, and specific enough to link repos on."""
    if not all(segments) or len(segments) < 2:
        return False                                  # empty segment ⇒ `//`, `/**`, a glob
    if segments[0].casefold() in _FS_ROOT_SEGMENTS:
        return False
    if segments[-1].casefold().endswith(_ASSET_SUFFIXES):
        return False
    named = [s for s in segments if not _is_route_prefix(s)]
    if not named:
        return False                                  # `/api/v1` names a namespace, not an endpoint
    return not (len(named) == 1 and named[0].casefold() in _TRIVIAL_ROUTE_TAILS)


def _is_route_prefix(segment: str) -> bool:
    return (segment.casefold() in _ROUTE_PREFIX_SEGMENTS
            or _VERSION_SEGMENT_RE.match(segment) is not None)


def _env_token(name: str) -> "str | None":
    """Keep an environment variable name only if it is specific enough to mean something."""
    if len(name) < _MIN_ENV_NAME_LEN or "_" not in name or name in _UBIQUITOUS_ENV_VARS:
        return None
    return name


def _graphql_token(name: str) -> "str | None":
    from graphify.workspace import is_generic_label

    if len(name) < _MIN_GQL_NAME_LEN or is_generic_label(name):
        return None
    return name


def _extract_tokens(text: str, path: Path) -> "dict[str, list[str]]":
    """Every shareable token in one file, keyed by signal kind."""
    routes = [_route_token(m) for m in _ROUTE_LITERAL_RE.findall(text)]
    routes += [_route_token(m) for m in _URL_LITERAL_RE.findall(text)]
    routes += [_route_token(m) for m in _INTERPOLATED_ROUTE_RE.findall(text)]
    envs = [_env_token(m) for m in _ENV_ACCESS_RE.findall(text)]
    if path.suffix.lower() in _ENV_FILE_SUFFIXES or path.name.lower() in _SOURCE_FILENAMES:
        # `FOO=bar` and `${FOO}` are environment variables in a .env, compose file or
        # shell script; in a .py or .ts file the same shape is a plain constant.
        envs += [_env_token(m) for m in _ENV_INTERP_RE.findall(text)]
        envs += [_env_token(m) for m in _ENV_ASSIGN_RE.findall(text)]
    gql = [_graphql_token(m) for m in _GQL_OPERATION_RE.findall(text)]
    return {
        "route": [t for t in routes if t],
        "env": [t for t in envs if t],
        "graphql": [t for t in gql if t],
    }


# ── package manifests ─────────────────────────────────────────────────────────

def _specific_package_name(name: str) -> bool:
    """Whether a package name is distinctive enough to link two repos on.

    A scoped npm name (``@org/pkg``) or a module path (``example.com/org/svc``) is always
    specific. A bare ``api`` or ``client`` is not: the dependency would just as likely be
    the public package of that name.
    """
    from graphify.workspace import is_generic_label

    if not name or len(name) > 200:
        return False
    if "/" in name or "." in name:
        return True
    return len(name) >= 6 and not is_generic_label(name)


def _parse_package_json(text: str) -> "tuple[str, list[str]]":
    data = json.loads(text)
    if not isinstance(data, dict):
        return "", []
    deps: list[str] = []
    for key in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies"):
        block = data.get(key)
        if isinstance(block, dict):
            deps.extend(str(k) for k in block)
    name = data.get("name")
    return (str(name) if isinstance(name, str) else ""), deps


def _parse_cargo_toml(text: str) -> "tuple[str, list[str]]":
    toml = _toml_module()
    if toml is None:
        return "", []
    data = toml.loads(text)
    package = data.get("package") if isinstance(data.get("package"), dict) else {}
    deps: list[str] = []
    for key in ("dependencies", "dev-dependencies", "build-dependencies"):
        block = data.get(key)
        if isinstance(block, dict):
            deps.extend(str(k) for k in block)
    name = package.get("name") if isinstance(package, dict) else None
    return (str(name) if isinstance(name, str) else ""), deps


def _toml_module():
    """``tomllib`` (3.11+) or the ``tomli`` backport, or ``None`` on 3.10 without it."""
    try:
        import tomllib
        return tomllib
    except ImportError:
        try:
            import tomli
            return tomli
        except ImportError:
            return None


def _parse_manifest(path: Path, text: str) -> "tuple[str, list[str]]":
    """``(published name, declared dependency names)`` for one manifest file."""
    from graphify.manifest_ingest import _parse_gomod, _parse_pyproject

    name = path.name.lower()
    try:
        if name == "package.json":
            return _parse_package_json(text)
        if name == "cargo.toml":
            return _parse_cargo_toml(text)
        info = _parse_pyproject(text) if name == "pyproject.toml" else _parse_gomod(text)
    except Exception:  # noqa: BLE001 — a malformed manifest must not abort inference
        return "", []
    if not info:
        return "", []
    return str(info.get("name") or ""), [str(d) for d in info.get("deps", [])]


# ── the bounded walk ──────────────────────────────────────────────────────────

def _is_scannable(path: Path) -> bool:
    return path.suffix.lower() in _SOURCE_SUFFIXES or path.name.lower() in _SOURCE_FILENAMES


def _read_text(path: Path) -> "str | None":
    """File contents, or ``None`` when it is too big, unreadable, or binary."""
    try:
        if path.stat().st_size > _MAX_FILE_BYTES:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in data[:4096]:
        return None
    return data.decode("utf-8", errors="replace")


def _iter_repo_files(root: Path, *, want_source: bool, exclude: "frozenset | None" = None):
    """Yield ``(path, rel_posix)`` for every manifest and, optionally, source file.

    Prunes vendor and build trees in place (``os.walk`` honours edits to *dirnames* when
    walking top-down) and stops once the per-repo file budget is spent. ``exclude`` holds
    the other repos' checkout roots: in a monorepo one registered repo can sit inside
    another, and walking into it would find every one of its tokens in the outer repo too
    and link the two on all of them.
    """
    seen = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in _SKIP_DIRS
            and not d.endswith(".egg-info")
            and (not exclude or Path(dirpath, d).resolve() not in exclude)
        )
        for filename in sorted(filenames):
            path = Path(dirpath) / filename
            lowered = filename.lower()
            if lowered not in _MANIFEST_FILENAMES and not (want_source and _is_scannable(path)):
                continue
            seen += 1
            if seen > _MAX_FILES_PER_REPO:
                return
            try:
                yield path, path.relative_to(root).as_posix()
            except ValueError:
                continue


def collect_repo_evidence(
    root: Path, *, scan_source: bool = False, exclude_roots: "list | None" = None
) -> dict:
    """Gather one repo's shareable evidence.

    Returns ``{"packages": {name: rel_file}, "dependencies": {name: rel_file},
    "tokens": {kind: {token: rel_file}}}``. Each token maps to the single file that best
    represents it (most occurrences, then shortest path), so a route used in forty files
    still anchors to one node instead of forty.

    ``scan_source=False`` reads package manifests only — cheap enough to run by default.
    ``exclude_roots`` are other repos' checkouts to walk around; see :func:`_iter_repo_files`.
    """
    packages: dict = {}
    dependencies: dict = {}
    counts: dict = {"route": {}, "env": {}, "graphql": {}}
    budget = _MAX_TOTAL_BYTES_PER_REPO
    exclude = frozenset(Path(p).resolve() for p in (exclude_roots or []))

    for path, rel in _iter_repo_files(root, want_source=scan_source, exclude=exclude):
        text = _read_text(path)
        if text is None:
            continue
        budget -= len(text)
        if budget < 0:
            break
        if path.name.lower() in _MANIFEST_FILENAMES:
            _record_manifest(path, text, rel, packages, dependencies)
        if scan_source:
            for kind, tokens in _extract_tokens(text, path).items():
                for token in tokens:
                    counts[kind].setdefault(token, {})
                    counts[kind][token][rel] = counts[kind][token].get(rel, 0) + 1

    return {
        "packages": packages,
        "dependencies": dependencies,
        "tokens": {kind: {t: _best_file(files) for t, files in by_token.items()}
                   for kind, by_token in counts.items()},
    }


def _record_manifest(path: Path, text: str, rel: str, packages: dict, dependencies: dict) -> None:
    name, deps = _parse_manifest(path, text)
    if _specific_package_name(name):
        packages.setdefault(name, rel)
    for dep in deps:
        if _specific_package_name(dep):
            dependencies.setdefault(dep, rel)


def _best_file(files: dict) -> str:
    """The file that best represents a token: most occurrences, then shortest path."""
    return min(files, key=lambda rel: (-files[rel], len(rel), rel))
