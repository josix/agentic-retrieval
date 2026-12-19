# Persistence and cache

On-disk persistence for fitted retrievers, keyed by project path
(`engine/retrieval/persistence.py`). Stdlib-only (`json`, `hashlib`, `os`,
`pathlib`, `time`).

## Cache directory scheme

By default, the cache lives in-project at `<project-root>/.agentic-retrieval`
(`CACHE_DIRNAME`) — resolved from the indexed root's absolute path, so it
follows the project regardless of where it's checked out. This directory is
excluded from file discovery by name, so it never feeds back into an
index/query run.

Set the `RETRIEVAL_INDEX_DIR` environment variable to instead use a shared
base directory outside the project, keyed by a hash of the project path:
`cache_base_dir() / project_key(root)`, where:

- `cache_base_dir()` returns `Path(RETRIEVAL_INDEX_DIR)` when the variable
  is set, else `None` (meaning "use the in-project default" above).
- `project_key(root)` is the SHA-256 of the resolved, absolute POSIX path of
  `root`, truncated to **16 hex characters** — short enough for a directory
  name, long enough that collisions are not a practical concern. Different
  projects (and different checkouts of the same repo, since each resolves
  to a different absolute path) never collide.

Note: caches previously written under the old default,
`~/.cache/agentic-retrieval`, are no longer read or written by this engine
and can be deleted manually.

Each retriever gets its own data + meta file pair inside the per-project
cache directory, so different retrievers' caches for the same project
coexist:

| Retriever | Data file | Meta file |
|---|---|---|
| `lexical` / `lexical+ctx` | `lexical.json` | `meta.json` |
| `turbovec` | `turbovec.json` | `turbovec.meta.json` |
| `pi-serini` | `pi-serini.json` | `pi-serini.meta.json` |
| `hybrid` | `hybrid.json` | `hybrid.meta.json` |
| `treesitter` | `treesitter.json` | `treesitter.meta.json` |

`lexical` and `lexical+ctx` share one slot because a ctx index's persisted
state is plain `LexicalRetriever` data (the LLM context is baked into the
indexed text at build time); the meta's `retriever_name` records which of
the two built it last. `pi-serini` additionally keeps its binary Lucene
segments in a `lucene/` subdirectory of the same cache dir — its JSON file
only points at them. `turbovec` (and `hybrid`'s dense arm) persists docids,
units, a per-chunk `text_sha256` list and the raw embedding vectors (base64
little-endian float32, held in memory as a NumPy array) and rebuilds the
quantized ANN index on load.
`cached_retrievers(root)` returns a `{name: meta}` map of every parsable
cache slot for a root.

A single default `retrieval index` run (no `--retriever`, i.e. `all`)
populates several of these independent slots in one pass — `lexical`,
`turbovec`, `pi-serini`, `hybrid` and `treesitter` (whichever backends' extras
are present) — each with its own `fingerprint`/`created_at`/staleness, so e.g.
the `turbovec` slot can go stale and get rebuilt independently of the
`lexical` slot. Within that run, `hybrid` adopts the `lexical`/`turbovec`
arms just built when they are compatible (same lexical parameters; same
embedding model and `bit_width`), so the dense embeddings are computed once.
If `turbovec` was already up to date and not rebuilt, `hybrid` builds fully.

## `meta.json` fields

| Field | Type | Meaning |
|---|---|---|
| `fingerprint` | `str` | SHA-256 fingerprint of the corpus at index time (see below) |
| `corpus_root` | `str` | Resolved, absolute POSIX path of the indexed root |
| `created_at` | `str` | UTC timestamp, `%Y-%m-%dT%H:%M:%SZ` |
| `build_id` | `str` | Random id shared with the data file written by the same build (see [Atomic writes](#atomic-writes)); absent in caches written before it was introduced |
| `engine_version` | `str` | `retrieval.__version__` at index time |
| `doc_count` | `int` | Number of indexed **chunks** (one chunk-Document per span, docid `"{path}:{start}-{end}"`) — despite the name, this is a chunk count, not a file count |
| `file_count` | `int` | Number of distinct source files those chunks came from (`len(set(unit["source_path"] for unit in units))`); usually smaller than `doc_count` once a file yields more than one chunk |
| `retriever_name` | `str` | The `--retriever` value used to build this cache |
| `hyperparams` | `dict` (optional) | Only when built with `--auto` or a hyperparameter flag: the subset relevant to this strategy plus the chunking keys |
| `corpus_stats` | `dict` (optional) | Only when built with `--auto`: `n_chunks`, `mean_chunk_tokens`, `chunk_token_cv`, `auto`. Feeds `query --auto` |
| `loader_kw` | `dict` (optional) | Discovery overrides such as `--no-pdf`; persisted so they stay sticky across later flag-less runs |

Persisted `units` may carry an optional `metadata` object (for example the
msgid/msgstr fields of a PO entry); it is absent for non-PO units and for
caches written before 0.11.0, which load unchanged. The `tokenizer` entry in
`hyperparams` can be `plain`, `code` or `cjk`.

## Fingerprint

The fingerprint is a SHA-256 hash computed by `compute_fingerprint(root)`
over every file `discover_files(root)` returns, in deterministic sorted
order, one line per file:

```
<relpath>|<size>|<mtime_ns>\n
```

— `relpath` is the file's POSIX-style path relative to `root`, `size` is
`st_size`, and `mtime_ns` is `st_mtime_ns`. Any file added, removed,
resized, or touched (mtime change) alters the fingerprint, without reading
file contents. `is_stale(root, meta)` recomputes the current fingerprint
and compares it against `meta["fingerprint"]`. It is also stale when a PDF
sidecar was written as a stub before an extraction backend was available and
one is available now, and — when the caller passes hyperparameters (`index
--auto` or flags) — when the relevant ones differ from the recorded
`hyperparams`.

## Atomic writes

Every cache JSON file (data and meta alike) is written atomically:
`_atomic_write_json` writes to a uniquely named `.tmp` sibling file, then calls
`os.replace()` to move it into place. A crash mid-write never leaves a
half-written cache file for a future `load_index` to trip over — a
corrupt/incomplete JSON file causes `load_index` to return `None` (treated
as "no usable cache"), never a partially-written one.

Data and meta are two files, so `save_index` stamps both with one random
`build_id`. If the ids differ, because a build was killed between the two
writes or two processes built at once, the pair is treated as unusable and
the next `index` or `query` rebuilds it, even with `--stale-ok`. For an
explicit `--retriever lexical+ctx` that rebuild issues LLM calls, as it does
for a stale cache. Both files are fully written before either is moved into
place, so the gap in which this can happen is very short. Caches with no `build_id` in either
file (older versions) still load. There is no cross-process lock: concurrent
builds are safe but may repeat work. The Lucene directory of `pi-serini` is
rebuilt in place and is not covered by this check. `.tmp` files left by a
killed build are deleted by a later build once they are a day old.

## Embedding reuse

`turbovec` and `hybrid` rebuilds do not re-embed unchanged chunks. Each chunk
is keyed by `(model_name, sha256(chunk text))`; before a rebuild overwrites
the cache, the more recently written of `turbovec.json` and `hybrid.json`'s
dense arm (else the other one, if the first is unusable) is read as a seed and the vectors of every chunk whose key matches are copied
byte-for-byte. Only new or changed chunk texts are encoded (duplicates once);
if nothing changed, the embedding model is not even loaded until a query
needs it. `bit_width` does not affect reuse (stored vectors are
pre-quantization); a different `model_name` means no reuse. A seed that is
missing, corrupt or at an older schema is ignored and everything is encoded.
A seed whose vectors are unusable (NaN, infinity, or an absolute value of
1e16 or more) is rejected the same way, so plain `index`, `--force` and
`query` recover by themselves; with several candidates, the next one is tried.

`index --force` never reuses embeddings: every chunk is re-encoded. In a
`--retriever all --force` run, `hybrid` still adopts the `turbovec` arm built
in that same run rather than embedding twice. Limit: reuse is keyed on
`model_name` alone, so without `--force` replaced weights under an unchanged
`model_name` (for example a local model directory) are not detected and old
vectors are kept. After replacing a local model, run `index --force`.

## Freshness check (fast path)

The "is this cache up to date?" check used by `index` reads only the meta file
and the first 4 KB of the data file (`cache_is_loadable`), never the full
cache. The head must begin with `{"schema": <a loadable schema version>`, the
strategy's optional modules must be importable, and for `pi-serini` the
referenced Lucene directory must exist. A corrupt body past that head is not
detected here; `query` still performs a full `load_index` and rebuilds on
failure.

The corpus fingerprint is memoized per set of loader kwargs and computed once
per `index` run, with the loaded chunks shared across strategies. This did not
change the cache format (see the [changelog](../changelog.md), 0.12.1).

## `--force` / `--stale-ok` semantics

- **`index --force`**: rebuild unconditionally, even if a fresh (non-stale)
  cache already exists, and re-embed every chunk instead of reusing cached
  vectors (see [Embedding reuse](#embedding-reuse)). Without `--force`, `index` checks for an existing,
  non-stale cache first and skips the rebuild if found (the "fast path").
  `index --auto` or hyperparameter flags whose values differ from the
  recorded `hyperparams` trigger a rebuild even without `--force`.
- **`query --stale-ok`**: search the existing cached index even if it's
  stale (fingerprint mismatch), instead of auto-reindexing first. Without
  `--stale-ok`, `query` rebuilds automatically whenever the cache is
  missing or stale.

## `RETRIEVAL_INDEX_DIR` + self-indexing warning

The default, in-project cache directory (`.agentic-retrieval`) is excluded
from discovery by name, so the common case (no override) is safe. The
warning below now applies only to overrides.

!!! warning
    If `RETRIEVAL_INDEX_DIR` is pointed *inside* the indexed project root
    using a directory name other than `.agentic-retrieval`, the cache's
    `lexical.json`/`meta.json` get swept up as documents on the next
    index/query run (a feedback loop) — only `.agentic-retrieval` is
    excluded by default (see
    [customize indexing](../how-to/customize-indexing.md)), so any other
    cache dirname is fair game for re-indexing. Point `RETRIEVAL_INDEX_DIR`
    outside the project root instead.

## Media sidecars + extraction manifest live under the project root

`retrieval.extractors` writes sidecar transcripts and their manifest for
every `extractors.EXTRACTABLE_EXTENSIONS` file — three tiers: PDFs and
caption files (`.srt`, `.vtt`), agent-only media (`.docx`, `.pptx`, `.xlsx`,
`.png`, `.jpg`, `.jpeg`, `.gif`, `.webp`), and agent-orchestrated audio/video
(`.mp4`, `.mov`, `.mkv`, `.webm`, `.mp3`, `.m4a`, `.wav`, `.flac`) — under
`<project-root>/.agentic-retrieval/extracted/` — deliberately **always**
under the indexed root, even when `RETRIEVAL_INDEX_DIR` redirects the
retriever caches described above to a shared external directory. A sidecar
is a citation target a coding agent `Read()`s by project-relative path
(`docs/paper.pdf` indexes as
`.agentic-retrieval/extracted/docs/paper.pdf.md`), so it has to live inside
the tree being indexed regardless of where the retriever cache itself is
kept.

The extraction cache (`.agentic-retrieval/extracted/manifest.json`) is keyed
on each source file's content identity (see "Source identity" below) plus
the extractor's own version string (`extractors.extractor_version_for`) — a
content change or an extractor upgrade both force re-extraction; an
unchanged file across repeated calls (e.g. `index --auto`'s multiple loader
passes in one run) is a cache hit. See [Customize
indexing](../how-to/customize-indexing.md#pdf-auto-indexing) and the
[`extractors` API reference](api/extractors.md).

### Source identity: content hash vs. stat-only

Every manifest entry carries a sibling `identity` field alongside its
`sha256` key: `"sha256/1"` for PDFs, caption files, and agent-only media
(a real SHA-256 of the source's bytes), or `"stat/1"` for
agent-orchestrated audio/video only, where the `sha256` field is actually
`sha256("stat/1|{size}|{mtime_ns}")` — computed from a single `os.stat()`
call, never a byte read. This is deliberate: audio/video files are uncapped
at discovery and can be arbitrarily large, so the engine never allocates a
buffer to hash bytes it would then discard. The trade-off is a false cache
hit if an in-place edit happens to preserve both file size and mtime
(impossible under `"sha256/1"`); `retrieval extract --force` is the escape
hatch when that matters. See the [`extractors` API
reference](api/extractors.md#stat-only-identity-for-tier-3-audiovideo) for
the full rationale.

### Agent-authored manifest entries

A sidecar registered via `retrieval sidecar --register` (see
[CLI reference](cli.md#sidecar)) writes `extractor_version:
"agent-authored/1"` instead of `pypdf-text/1`, plus three extra keys not
present on a pypdf-written entry: `authored_by` (`"agent"`), `authored_at`
(ISO-8601 UTC timestamp), and `sidecar_sha256` (the SHA-256 of the written
sidecar file's own bytes). Both extractor-version strings are accepted as
"fresh" by the cache-hit check, so an agent-authored entry is a durable,
first-class sidecar — not a stub awaiting a real extraction — and is never
silently superseded by a later `pypdf` install; only an explicit `retrieval
extract --force` overwrites it (with a `warning: overwriting N
agent-authored sidecar(s)` line on stderr).

`compute_fingerprint` mixes `sidecar_sha256` into a discovered PDF's
fingerprint line (`"relpath|size|mtime|sidecar_sha256"` instead of the
usual `"relpath|size|mtime"`) whenever that PDF's manifest entry is
agent-authored — so re-registering a changed transcript over an
otherwise-unchanged source PDF (same size/mtime) still flips the
fingerprint and triggers a reindex. A corpus with no agent-authored entries
fingerprints byte-identically to the pre-0.9.0 format.

## Schema versioning

Each persistable retriever carries its own `SCHEMA_VERSION`, bumped
whenever its persisted dict shape changes incompatibly. `from_dict()`
raises `ValueError` on an unrecognized schema version; `load_index`
catches this (along with `OSError`, `json.JSONDecodeError`, `KeyError`,
and the guidance `RuntimeError` raised when an optional backend needed to
deserialize is missing) and returns `None`, so callers reindex from
scratch rather than risk mis-parsing an incompatible on-disk cache.

**v1 -> v2**: every retriever's `SCHEMA_VERSION` bumped from `1` to `2`
when chunk-span metadata (`units`) was added to the persisted dict. A v1
cache on disk (missing `units`, `schema: 1`) is treated exactly like any
other unrecognized-schema cache: `from_dict` raises `ValueError`,
`load_index` returns `None`, and the caller (`_build_and_save` via
`_load_or_rebuild`/`_up_to_date_message`) transparently rebuilds a fresh v2
cache — no manual cache-clearing step is required after upgrading.

**v2 -> v3 (turbovec) / v3 -> v4 (hybrid)**: the dense arm now stores vectors
as base64 little-endian float32 (`{"encoding", "dtype", "shape", "data"}`)
plus `text_sha256` instead of a JSON list of float lists, which loads
without building Python lists. Existing turbovec v2 and hybrid v3 caches
still **load and serve queries** (no rebuild if the fingerprint is fresh) but
carry no hashes, so they give no embedding reuse: the next rebuild
re-embeds everything once and writes the new schema. A 0.13.0 engine
reading the new schema treats it as unrecognized and rebuilds.

## Next steps

- [CLI reference](cli.md)
- [Environment variables](environment-variables.md)
- [Reference: persistence internals](api/retrievers.md)
