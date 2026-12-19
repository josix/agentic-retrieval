"""On-disk persistence for fitted retrievers, keyed by project path.

Stdlib-only (``json``, ``hashlib``, ``importlib.util``, ``os``, ``pathlib``,
``re``, ``time``, ``uuid``) — each
retriever's cache is a pair of JSON files (data + meta, e.g. ``lexical.json``
+ ``meta.json`` for the lexical family, ``hybrid.json`` + ``hybrid.meta.json``
for hybrid) under a per-project directory. By default that directory is
``<project-root>/.agentic-retrieval`` (excluded from discovery by name); if
``RETRIEVAL_INDEX_DIR`` is set, caches instead live under
``<override>/<project_key>``, derived from the resolved, absolute project
root path, so different projects (and different checkouts of the same repo)
never collide — and different retrievers for the same project coexist.

The ``pi-serini`` retriever additionally keeps its binary Lucene segments in
a ``lucene/`` subdirectory of the same per-project cache dir; its JSON file
only points at them.

Staleness is detected via a **fingerprint**: a SHA-256 hash over every
discovered file's relative path, size, and mtime (nanoseconds). Any file
added, removed, resized, or touched changes the fingerprint, so
``is_stale`` catches content drift without re-reading file contents.

Writes are atomic (write to a uniquely named ``.tmp`` sibling, then
``os.replace``) so neither a crash mid-write nor a concurrent builder leaves
a half-written cache file for a future ``load_index`` to trip over. Data and
meta are still two separate files, so ``save_index`` stamps both with one
random ``build_id``; a pair whose ids differ (crash between the two writes,
or two builders interleaving) is unusable and gets rebuilt.

Warning: if ``RETRIEVAL_INDEX_DIR`` is pointed *inside* the indexed project
root using a directory name other than ``.agentic-retrieval``, the cache's
``lexical.json``/``meta.json`` get swept up as documents on the next
index/query run (a feedback loop) — only ``.agentic-retrieval`` (the
in-root default's name) is excluded by default, so any other cache dirname
is fair game for re-indexing.

Since retrievers now index chunk-granularity Documents (see
``retrieval.project_loader.load_chunk_documents``), a meta file's
``doc_count`` is a **chunk** count (one chunk-Document per indexed span,
docid ``"{path}:{start}-{end}"``), while ``file_count`` is the number of
distinct source files those chunks came from (``len(set(source_path for
each unit))``) — the two will usually differ once a file yields more than
one chunk.
"""

import contextlib
import dataclasses
import hashlib
import importlib.util
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

from retrieval import extractors
from retrieval.chunker import ChunkingPolicy
from retrieval.project_loader import discover_files
from retrieval.retrievers import (
    HybridRetriever,
    LexicalRetriever,
    PiSeriniRetriever,
    Retriever,
    TreeSitterRetriever,
    TurbovecRetriever,
)

#: Name of the per-project cache directory created under the project root
#: by default; also excluded from file discovery (see ``project_loader``)
#: so it never feeds back into an index/query run.
CACHE_DIRNAME = ".agentic-retrieval"

#: Loader kwargs whose persisted (JSON-list) form must be rehydrated back
#: into a frozenset before being passed to ``discover_files``/
#: ``compute_fingerprint`` — those three accept only frozensets.
_FROZENSET_LOADER_KEYS = frozenset({"extensions", "exclude_dirs", "include_basenames"})

#: Chunking-policy keys that affect every retriever's indexed text (not just
#: one retriever family), so they're always included in ``relevant_params``
#: regardless of a retriever class's own ``ACCEPTS``. Derived from
#: ``retrieval.chunker.ChunkingPolicy``'s own field names, so the two never
#: drift apart.
_CHUNKING_PARAM_KEYS = frozenset(f.name for f in dataclasses.fields(ChunkingPolicy))

#: Age after which a leftover ``.tmp`` file is considered abandoned.
_ORPHAN_TMP_SECONDS = 24 * 3600

#: A mismatched data/meta pair is re-checked this many times: the cause may be
#: a builder that is between its two ``os.replace`` calls right now.
_PAIR_READ_ATTEMPTS = 3
_PAIR_RETRY_SECONDS = 0.05

_LEXICAL_FILENAME = "lexical.json"
_META_FILENAME = "meta.json"

#: retriever name -> (data filename, meta filename, deserializer class).
#: ``lexical`` keeps the original filenames for backward compatibility, and
#: ``lexical+ctx`` shares them: its persisted state is plain LexicalRetriever
#: data (the LLM context is baked into the indexed text), so the two are one
#: cache slot — ``meta.json``'s ``retriever_name`` records which one built it.
_CACHE_LAYOUT = {
    "lexical": (_LEXICAL_FILENAME, _META_FILENAME, LexicalRetriever),
    "lexical+ctx": (_LEXICAL_FILENAME, _META_FILENAME, LexicalRetriever),
    "turbovec": ("turbovec.json", "turbovec.meta.json", TurbovecRetriever),
    "pi-serini": ("pi-serini.json", "pi-serini.meta.json", PiSeriniRetriever),
    "hybrid": ("hybrid.json", "hybrid.meta.json", HybridRetriever),
    "treesitter": ("treesitter.json", "treesitter.meta.json", TreeSitterRetriever),
}


def _layout(retriever_name: str) -> Tuple[str, str, Any]:
    try:
        return _CACHE_LAYOUT[retriever_name]
    except KeyError:
        raise ValueError(
            f"unknown retriever {retriever_name!r}; choose from {list(_CACHE_LAYOUT)}"
        ) from None


def cache_base_dir() -> Optional[Path]:
    """Return the shared base directory index caches live under, if overridden.

    Honors the ``RETRIEVAL_INDEX_DIR`` environment variable; returns ``None``
    when unset, meaning "use the per-project in-root default"
    (``<project-root>/.agentic-retrieval``) instead of a shared base dir.
    """
    override = os.environ.get("RETRIEVAL_INDEX_DIR")
    if override:
        return Path(override)
    return None


def project_key(root: "os.PathLike[str] | str") -> str:
    """Return a short, stable, filesystem-safe key for *root*.

    Derived from the SHA-256 of the resolved, absolute POSIX path, truncated
    to 16 hex characters — short enough for a directory name, long enough
    that collisions are not a practical concern.
    """
    resolved = Path(root).resolve().as_posix()
    return hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]


def index_dir(root: "os.PathLike[str] | str") -> Path:
    """Return the per-project cache directory for *root* (may not exist yet).

    When ``RETRIEVAL_INDEX_DIR`` is set, caches live under
    ``<override>/<project_key(root)>`` (a shared base dir keyed by hash).
    Otherwise they live under ``<project-root>/.agentic-retrieval``.
    """
    base = cache_base_dir()
    if base is not None:
        return base / project_key(root)
    return Path(root).resolve() / CACHE_DIRNAME


def compute_fingerprint(root: "os.PathLike[str] | str", **loader_kw: Any) -> str:
    """Return a SHA-256 fingerprint of every discoverable file under *root*.

    One ``"relpath|st_size|st_mtime_ns\\n"`` line per file, in the same
    deterministic sorted order ``discover_files`` returns, hashed together —
    so any file addition, removal, resize, or mtime change (edit) alters the
    fingerprint, without reading file contents.

    For a discovered file whose suffix is in
    ``extractors.EXTRACTABLE_EXTENSIONS`` (e.g. a PDF) *and* whose manifest
    entry is agent-authored (``register_sidecar``, not pypdf), the line
    instead becomes ``"relpath|st_size|st_mtime_ns|sidecar_sha256\\n"`` —
    re-registering a changed transcript over an *unchanged* source PDF
    (same size/mtime) must still flip the fingerprint, or a stale cache
    would never notice the new transcript content. The manifest is loaded
    lazily, at most once, on the first extractable-suffix file encountered
    (most corpora have zero PDFs, so this stays a no-op read for them).
    Invariant: a corpus with no agent-authored manifest entries fingerprints
    byte-identically to the pre-0.9.0 format — this extension only ever
    appends a field, never rewrites the base line.
    """
    root_path = Path(root)
    digest = hashlib.sha256()
    entries: Optional[Dict[str, Any]] = None
    for file_path in discover_files(root_path, **loader_kw):
        rel = file_path.relative_to(root_path).as_posix()
        stat = file_path.stat()
        line = f"{rel}|{stat.st_size}|{stat.st_mtime_ns}"
        if file_path.suffix.lower() in extractors.EXTRACTABLE_EXTENSIONS:
            if entries is None:
                entries = extractors.load_manifest(root_path).get("entries", {})
            revision = extractors.agent_sidecar_revision(entries.get(rel) or {})
            if revision:
                line = f"{line}|{revision}"
        digest.update((line + "\n").encode("utf-8"))
    return digest.hexdigest()


def _atomic_write_json(*files: Tuple[Path, Dict[str, Any]]) -> None:
    """Write each ``(path, data)`` as JSON atomically (tmp file + ``os.replace``).

    Every tmp file is complete before the first is moved into place, so
    several files change over within moments of each other, in the given
    order. Tmp names are unique per call: with a shared one, a second builder
    could truncate the file the first is about to move.
    """
    tmp_paths = [path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp") for path, _data in files]
    try:
        for tmp_path, (_path, data) in zip(tmp_paths, files):
            tmp_path.write_text(json.dumps(data), encoding="utf-8")
        for tmp_path, (path, _data) in zip(tmp_paths, files):
            os.replace(tmp_path, path)
    except BaseException:
        for tmp_path in tmp_paths:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise


def _sweep_orphan_tmp(directory: Path) -> None:
    """Delete ``.tmp`` files a killed builder left behind (best effort). Only
    ones older than a day, so a running builder's file is never touched."""
    cutoff = time.time() - _ORPHAN_TMP_SECONDS
    for tmp_path in directory.glob("*.json*.tmp"):
        with contextlib.suppress(OSError):
            if tmp_path.stat().st_mtime < cutoff:
                tmp_path.unlink()


def relevant_params(retriever_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """Return the subset of *params* that actually affects *retriever_name*.

    Intersects *params* with the retriever class's own ``ACCEPTS`` (defaults
    to an empty set for retrievers that don't declare one yet) plus the
    chunking-policy keys, which affect every retriever's indexed text
    regardless of family.
    """
    _data_filename, _meta_filename, cls = _layout(retriever_name)
    accepts = getattr(cls, "ACCEPTS", frozenset())
    keys = accepts | _CHUNKING_PARAM_KEYS
    return {k: v for k, v in params.items() if k in keys}


def _serializable_loader_kw(loader_kw: Dict[str, Any]) -> Dict[str, Any]:
    """JSON-safe form of a loader-kwargs dict: frozensets/sets become sorted
    lists (restored back into frozensets by ``loader_kw_from_meta``)."""
    result: Dict[str, Any] = {}
    for key, value in loader_kw.items():
        if isinstance(value, (frozenset, set)):
            result[key] = sorted(value)
        else:
            result[key] = value
    return result


def loader_kw_from_meta(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Rehydrate a meta's persisted ``loader_kw`` block back into the kwargs
    ``discover_files``/``compute_fingerprint`` expect (frozensets for the
    keys that need them)."""
    loader_kw = meta.get("loader_kw") or {}
    result: Dict[str, Any] = {}
    for key, value in loader_kw.items():
        if key in _FROZENSET_LOADER_KEYS and isinstance(value, list):
            result[key] = frozenset(value)
        else:
            result[key] = value
    return result


def save_index(
    retriever: Retriever,
    root: "os.PathLike[str] | str",
    fingerprint: str,
    retriever_name: str,
    engine_version: str,
    *,
    params: Optional[Dict[str, Any]] = None,
    corpus_stats: Optional[Dict[str, Any]] = None,
    loader_kw: Optional[Dict[str, Any]] = None,
) -> Path:
    """Persist a fitted *retriever* + metadata for *root*, atomically.

    Writes the retriever's serialized state and its meta file (fingerprint,
    corpus root, creation time, engine version, doc count, retriever name)
    into ``index_dir(root)``, creating the directory if needed; filenames are
    per-retriever (see ``_CACHE_LAYOUT``), so different retrievers' caches
    for the same root coexist. Returns the directory written to.

    When *params* is given, the meta gains a ``"hyperparams"`` block —
    the subset of *params* relevant to *retriever_name* (see
    ``relevant_params``) — used by ``is_stale`` to detect a hyperparameter
    change even when the corpus fingerprint hasn't moved. *corpus_stats* and
    *loader_kw* are recorded verbatim (JSON-safe-ified) when given; all three
    are omitted from the meta entirely when not supplied, preserving today's
    meta shape for callers that don't pass them.
    """
    data_filename, meta_filename, _cls = _layout(retriever_name)
    directory = index_dir(root)
    directory.mkdir(parents=True, exist_ok=True)

    _sweep_orphan_tmp(directory)

    build_id = uuid.uuid4().hex
    payload = retriever.to_dict()
    # ``schema`` then ``build_id`` lead the file: ``cache_is_loadable`` reads
    # both from its first bytes.
    data = {"schema": payload["schema"], "build_id": build_id, **payload}

    units = data.get("units", [])
    file_count = len({u["source_path"] for u in units}) if units else 0
    meta = {
        "fingerprint": fingerprint,
        "corpus_root": Path(root).resolve().as_posix(),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "engine_version": engine_version,
        "doc_count": len(data.get("docids", [])),
        "file_count": file_count,
        "retriever_name": retriever_name,
        "build_id": build_id,
    }
    if params is not None:
        meta["hyperparams"] = relevant_params(retriever_name, params)
    if corpus_stats is not None:
        meta["corpus_stats"] = corpus_stats
    if loader_kw is not None:
        meta["loader_kw"] = _serializable_loader_kw(loader_kw)
    _atomic_write_json((directory / data_filename, data), (directory / meta_filename, meta))

    return directory


def load_index(
    root: "os.PathLike[str] | str",
    retriever_name: str = "lexical",
) -> Optional[Tuple[Retriever, Dict[str, Any]]]:
    """Load a previously saved ``(retriever, meta)`` pair for *root*.

    Returns ``None`` if no cache exists for *retriever_name*, or if it
    exists but cannot be parsed/validated (missing files, corrupt JSON,
    missing keys, an unsupported schema version, data and meta from different
    builds, or a missing optional backend needed to deserialize it) —
    callers should treat ``None`` as "no usable cache" and reindex.
    """
    data_filename, meta_filename, retriever_cls = _layout(retriever_name)
    directory = index_dir(root)
    try:
        for _attempt in range(_PAIR_READ_ATTEMPTS):
            # Cheap check first: never parse a big file just to discard it.
            if not _pair_matches(directory / data_filename, directory / meta_filename):
                return None
            data = json.loads((directory / data_filename).read_text(encoding="utf-8"))
            meta = json.loads((directory / meta_filename).read_text(encoding="utf-8"))
            # Compare again: a builder may have replaced one since the check.
            if data.get("build_id") == meta.get("build_id"):
                break
        else:
            return None
        retriever = retriever_cls.from_dict(data)
    except (
        OSError, KeyError, ValueError, RuntimeError,
        # A well-formed JSON file can still hold values of the wrong type.
        TypeError, AttributeError, IndexError, OverflowError,
    ):
        return None
    return retriever, meta


def read_meta(
    root: "os.PathLike[str] | str", retriever_name: str = "lexical"
) -> Optional[Dict[str, Any]]:
    """Read only the (small) meta file for *retriever_name*; ``None`` if it
    is missing, unreadable or not a JSON object. Uses the same file
    ``load_index`` reads, so the shared lexical/lexical+ctx slot behaves alike.
    """
    _data_filename, meta_filename, _cls = _layout(retriever_name)
    try:
        meta = json.loads((index_dir(root) / meta_filename).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return meta if isinstance(meta, dict) else None


_HEAD_BYTES = 4096
_SCHEMA_HEAD_RE = re.compile(rb'\{"schema": (\d+)[,}]')
_BUILD_ID_HEAD_RE = re.compile(rb'\{"schema": \d+, "build_id": "([0-9a-f]+)"')
_INDEX_DIR_HEAD_RE = re.compile(rb'"index_dir": (null|"(?:[^"\\]|\\.)*")')


def _pair_matches(data_path: Path, meta_path: Path) -> bool:
    """Whether data and meta come from the same build, reading only the head
    of the data file. Caches from before ``build_id`` existed have it in
    neither file and match. Raises ``OSError``/``ValueError`` if unreadable."""
    for attempt in range(_PAIR_READ_ATTEMPTS):
        if attempt:
            time.sleep(_PAIR_RETRY_SECONDS)
        with open(data_path, "rb") as handle:
            head = _BUILD_ID_HEAD_RE.match(handle.read(_HEAD_BYTES))
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta_id = meta.get("build_id") if isinstance(meta, dict) else None
        if (head.group(1).decode("ascii") if head else None) == meta_id:
            return True
    return False


def _modules_available(modules: Tuple[str, ...]) -> bool:
    for module in modules:
        try:
            if importlib.util.find_spec(module) is None:
                return False
        except (ImportError, ValueError):
            return False
    return True


def _lucene_dir_exists(head: bytes) -> bool:
    match = _INDEX_DIR_HEAD_RE.search(head)
    if match is None:
        return False
    try:
        index_path = json.loads(match.group(1))
    except json.JSONDecodeError:
        return False
    return bool(index_path) and Path(index_path).is_dir()


def cache_is_loadable(root: "os.PathLike[str] | str", retriever_name: str = "lexical") -> bool:
    """Cheap approximation of ``load_index(...) is not None`` that never
    parses the (potentially multi-GB) data file.

    Probes only the first few KB of the data file: it must exist and begin
    with ``{"schema": <a loadable schema version>`` (every ``to_dict`` emits
    ``schema`` first; writes are atomic so a valid head implies a complete
    file), its ``build_id`` must match the meta file's, the
    retriever's optional modules must be importable, and for ``pi-serini``
    the referenced Lucene directory must exist. A corrupt body after a valid
    head is not detected here; the query path still performs a full
    ``load_index`` and rebuilds on failure.
    """
    data_filename, meta_filename, retriever_cls = _layout(retriever_name)
    try:
        with open(index_dir(root) / data_filename, "rb") as handle:
            head = handle.read(_HEAD_BYTES)
    except OSError:
        return False
    match = _SCHEMA_HEAD_RE.match(head)
    loadable = getattr(retriever_cls, "LOADABLE_SCHEMAS", frozenset({retriever_cls.SCHEMA_VERSION}))
    if match is None or int(match.group(1)) not in loadable:
        return False
    directory = index_dir(root)
    try:
        if not _pair_matches(directory / data_filename, directory / meta_filename):
            return False
    except (OSError, ValueError):
        pass  # no readable meta to compare with; callers check the meta themselves
    if not _modules_available(tuple(getattr(retriever_cls, "REQUIRED_MODULES", ()))):
        return False
    if retriever_name == "pi-serini":
        return _lucene_dir_exists(head)
    return True


def _head_schema(path: Path) -> Optional[int]:
    """Schema number from the first bytes of *path*, or ``None``."""
    try:
        with open(path, "rb") as handle:
            match = _SCHEMA_HEAD_RE.match(handle.read(_HEAD_BYTES))
    except OSError:
        return None
    return int(match.group(1)) if match else None


def _seed_from_file(path: Path, schema: int, key: Optional[str]) -> Optional[Dict[str, Any]]:
    """Parse *path* (only if its head schema is *schema*) and return the dense
    payload (nested under *key* when given) if it carries ``text_sha256``."""
    if _head_schema(path) != schema:
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    dense = data.get(key) if key else data
    if isinstance(dense, dict) and dense.get("text_sha256"):
        return dense
    return None


def iter_embedding_seeds(
    root: "os.PathLike[str] | str", prefer: str = "turbovec"
) -> Iterator[Dict[str, Any]]:
    """Lazily yield prior dense-arm payloads usable to reuse embeddings.

    The most recently written cache comes first (*prefer*, ``"turbovec"`` or
    ``"hybrid"``, breaks a tie), so a stale cache of one kind never shadows a
    newer one of the other; the older follows, so a consumer can fall back
    when the first is incompatible (e.g. another model). Files not at the current schema (no
    ``text_sha256``, e.g. v2) are skipped after a head probe so a huge legacy
    cache is never fully parsed. Never raises.
    """
    directory = index_dir(root)
    candidates = [
        ("turbovec.json", TurbovecRetriever.SCHEMA_VERSION, None),
        ("hybrid.json", HybridRetriever.SCHEMA_VERSION, "dense"),
    ]
    if prefer == "hybrid":
        candidates.reverse()

    def written_at(candidate: Tuple[str, int, Optional[str]]) -> int:
        try:
            return (directory / candidate[0]).stat().st_mtime_ns
        except OSError:
            return -1

    candidates.sort(key=written_at, reverse=True)  # stable: a tie keeps *prefer* first
    for filename, schema, key in candidates:
        try:
            seed = _seed_from_file(directory / filename, schema, key)
        except (OSError, ValueError, TypeError, AttributeError):
            continue
        if seed is not None:
            yield seed


def load_embedding_seed(
    root: "os.PathLike[str] | str", prefer: str = "turbovec"
) -> Optional[Dict[str, Any]]:
    """First payload from :func:`iter_embedding_seeds`, or ``None``."""
    return next(iter_embedding_seeds(root, prefer), None)


def fingerprint_memoized(
    root: "os.PathLike[str] | str", memo: Optional[Dict[str, str]] = None, **loader_kw: Any
) -> str:
    """``compute_fingerprint`` cached in *memo*, keyed by the loader kwargs.
    ``memo=None`` computes without caching."""
    if memo is None:
        return compute_fingerprint(root, **loader_kw)
    key = json.dumps(_serializable_loader_kw(loader_kw), sort_keys=True, default=repr)
    if key not in memo:
        memo[key] = compute_fingerprint(root, **loader_kw)
    return memo[key]


def cached_retrievers(root: "os.PathLike[str] | str") -> Dict[str, Dict[str, Any]]:
    """Map of cached retriever name -> meta dict for *root*.

    Only inspects the (small) meta files, so it never triggers a heavyweight
    deserialize; entries whose meta is missing or corrupt are skipped. For
    the shared lexical/lexical+ctx slot, the name comes from the meta's own
    ``retriever_name`` (whichever of the two built the cache last).
    """
    directory = index_dir(root)
    found: Dict[str, Dict[str, Any]] = {}
    seen_meta_files = set()
    for name, (_data_filename, meta_filename, _cls) in _CACHE_LAYOUT.items():
        if meta_filename in seen_meta_files:
            continue
        seen_meta_files.add(meta_filename)
        try:
            meta = json.loads((directory / meta_filename).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        found[meta.get("retriever_name", name)] = meta
    return found


def is_stale(
    root: "os.PathLike[str] | str",
    meta: Dict[str, Any],
    *,
    params: Optional[Dict[str, Any]] = None,
    fingerprint_memo: Optional[Dict[str, str]] = None,
    **loader_kw: Any,
) -> bool:
    """Return True if *root* + *meta* should be rebuilt.

    True when the current fingerprint differs from *meta*'s, OR (when
    *params* is given) the relevant subset of *params* for *meta*'s
    retriever differs from *meta*'s persisted ``"hyperparams"`` (compared as
    ``json.dumps(..., sort_keys=True)`` strings, so key order never causes a
    false positive). *params* being ``None`` (the default) preserves today's
    fingerprint-only behavior. A pre-upgrade meta with no ``"hyperparams"``
    key is always considered stale under any non-``None`` *params*, forcing
    a one-time rebuild that then records the block going forward.

    Also True when ``extractors.needs_reextraction(root)`` — a PDF sidecar
    was written as a ``backend-missing`` stub before the ``pdf`` extra was
    installed, and a backend is now available, so the index should be
    rebuilt to pick up real extracted text.

    Explicit *loader_kw* takes precedence for fingerprinting; otherwise the
    loader kwargs are rehydrated from *meta*'s persisted ``"loader_kw"``
    block (see ``loader_kw_from_meta``), falling back to ``discover_files``'
    own defaults when neither is available.
    """
    resolved_loader_kw = loader_kw if loader_kw else loader_kw_from_meta(meta)
    current = fingerprint_memoized(root, fingerprint_memo, **resolved_loader_kw)
    if current != meta.get("fingerprint"):
        return True
    if extractors.needs_reextraction(root):
        return True
    if params is None:
        return False
    retriever_name = meta.get("retriever_name", "lexical")
    relevant = relevant_params(retriever_name, params)
    persisted = meta.get("hyperparams")
    return json.dumps(relevant, sort_keys=True) != json.dumps(persisted, sort_keys=True)
