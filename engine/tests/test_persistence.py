"""Tests for retrieval.persistence.

Covers: to_dict/from_dict fidelity (BM25Index, TfidfIndex, LexicalRetriever)
including round-trip search equality; fingerprint stability and sensitivity
to content/add/remove changes; is_stale before/after a file touch;
load_index's None-on-missing/corrupt behavior; project_key uniqueness per
root; and the RETRIEVAL_INDEX_DIR env override.
"""

import hashlib
import json
import os
import pathlib
import sys
import tempfile
import unittest

_ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from unittest import mock  # noqa: E402

from test_retrievers import _DIM, _NUMPY_INSTALLED, _chunk_docs, _FakeST, _FakeTQI  # noqa: E402

from retrieval import extractors  # noqa: E402
from retrieval.bm25 import BM25Index  # noqa: E402
from retrieval.document import Document  # noqa: E402
from retrieval.persistence import (  # noqa: E402
    cache_base_dir,
    cache_is_loadable,
    cached_retrievers,
    compute_fingerprint,
    index_dir,
    is_stale,
    iter_embedding_seeds,
    load_embedding_seed,
    load_index,
    loader_kw_from_meta,
    project_key,
    read_meta,
    relevant_params,
    save_index,
)
from retrieval.project_loader import (  # noqa: E402
    discover_files,
    load_chunk_documents,
    load_documents,
)
from retrieval.retrievers import (  # noqa: E402
    HybridRetriever,
    LexicalRetriever,
    TreeSitterRetriever,
    TurbovecRetriever,
)
from retrieval.tfidf import TfidfIndex  # noqa: E402

if _NUMPY_INSTALLED:
    import numpy as np

try:
    import turbovec  # noqa: F401

    _TURBOVEC_INSTALLED = True
except ImportError:
    _TURBOVEC_INSTALLED = False

try:
    import pyserini  # noqa: F401

    _PYSERINI_INSTALLED = True
except ImportError:
    _PYSERINI_INSTALLED = False


def _write(path: pathlib.Path, content: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _bump_mtime(path: pathlib.Path) -> None:
    """Advance *path*'s mtime by 1s (in ns) so a fingerprint change is guaranteed
    regardless of filesystem mtime resolution."""
    new_ns = path.stat().st_mtime_ns + 1_000_000_000
    os.utime(path, ns=(new_ns, new_ns))


class TestPersistence(unittest.TestCase):
    """Shared read-only project fixture; RETRIEVAL_INDEX_DIR is redirected per test."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.root = pathlib.Path(cls.tmpdir.name) / "project"
        _write(cls.root / "a.txt", "routers forward packets between networks and carry data")
        _write(cls.root / "b.txt", "photosynthesis converts sunlight into chemical energy")
        _write(cls.root / "sub" / "c.md", "the asteroid belt lies between mars and jupiter")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmpdir.cleanup()

    def setUp(self) -> None:
        self._cache_tmp = tempfile.TemporaryDirectory()
        self._old_env = os.environ.get("RETRIEVAL_INDEX_DIR")
        os.environ["RETRIEVAL_INDEX_DIR"] = self._cache_tmp.name

    def tearDown(self) -> None:
        if self._old_env is None:
            os.environ.pop("RETRIEVAL_INDEX_DIR", None)
        else:
            os.environ["RETRIEVAL_INDEX_DIR"] = self._old_env
        self._cache_tmp.cleanup()

    # -- to_dict/from_dict fidelity ---------------------------------------

    def test_tfidf_to_dict_from_dict_fidelity(self) -> None:
        docs = [d.text for d in load_documents(self.root)]
        index = TfidfIndex()
        index.fit(docs)
        data = index.to_dict()
        json.dumps(data)  # must be JSON-safe
        restored = TfidfIndex.from_dict(data)
        for query in ("routers packets", "photosynthesis energy", "asteroid belt"):
            self.assertEqual(index.query(query), restored.query(query))

    def test_bm25_to_dict_from_dict_fidelity(self) -> None:
        docs = [d.text for d in load_documents(self.root)]
        index = BM25Index(k1=1.3, b=0.8)
        index.fit(docs)
        data = index.to_dict()
        json.dumps(data)  # must be JSON-safe
        restored = BM25Index.from_dict(data)
        self.assertEqual(restored.k1, 1.3)
        self.assertEqual(restored.b, 0.8)
        for query in ("routers packets", "photosynthesis energy", "asteroid belt"):
            self.assertEqual(index.query(query), restored.query(query))

    def test_lexical_retriever_round_trip_search_equality(self) -> None:
        docs = load_documents(self.root)
        retriever = LexicalRetriever()
        retriever.index(docs)
        data = retriever.to_dict()
        json.dumps(data)  # must be JSON-safe
        restored = LexicalRetriever.from_dict(data)
        for query in (
            "what carries data between networks",
            "how do plants convert light into energy",
            "asteroid belt mars jupiter",
            "no shared vocabulary whatsoever xyzzy",
        ):
            self.assertEqual(retriever.search(query, top_k=3), restored.search(query, top_k=3))

    def test_lexical_retriever_from_dict_rejects_unknown_schema(self) -> None:
        docs = load_documents(self.root)
        retriever = LexicalRetriever()
        retriever.index(docs)
        data = retriever.to_dict()
        data["schema"] = 999
        with self.assertRaises(ValueError):
            LexicalRetriever.from_dict(data)

    def test_stale_v1_schema_cache_forces_rebuild(self) -> None:
        """A v1 (pre-units) on-disk cache must not be mis-parsed: load_index
        treats an unrecognized schema as "no usable cache", so callers fall
        back to a fresh rebuild rather than crashing or silently missing spans."""
        docs = load_documents(self.root)
        retriever = LexicalRetriever()
        retriever.index(docs)
        save_index(retriever, self.root, compute_fingerprint(self.root), "lexical", "0.2.0")

        directory = index_dir(self.root)
        data = json.loads((directory / "lexical.json").read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], 3)
        # Simulate a stale v1 cache (no "units" key, old schema number).
        data["schema"] = 1
        del data["units"]
        (directory / "lexical.json").write_text(json.dumps(data), encoding="utf-8")

        self.assertIsNone(load_index(self.root, "lexical"))

    def test_genuine_v2_schema_payload_forces_rebuild(self) -> None:
        """A real v2 (pre-tokenizer-mode) on-disk cache — same shape as
        today's v3 except for the schema number itself — must also be
        rejected, not silently mis-parsed as v3."""
        docs = load_documents(self.root)
        retriever = LexicalRetriever()
        retriever.index(docs)
        save_index(retriever, self.root, compute_fingerprint(self.root), "lexical", "0.5.0")

        directory = index_dir(self.root)
        data = json.loads((directory / "lexical.json").read_text(encoding="utf-8"))
        data["schema"] = 2
        (directory / "lexical.json").write_text(json.dumps(data), encoding="utf-8")

        self.assertIsNone(load_index(self.root, "lexical"))

    # -- fingerprint --------------------------------------------------------

    def test_fingerprint_is_stable_across_calls(self) -> None:
        self.assertEqual(compute_fingerprint(self.root), compute_fingerprint(self.root))

    def test_fingerprint_changes_on_content_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            path = root / "x.txt"
            _write(path, "hello")
            fp1 = compute_fingerprint(root)
            _write(path, "hello world, much longer now")
            _bump_mtime(path)
            fp2 = compute_fingerprint(root)
            self.assertNotEqual(fp1, fp2)

    def test_fingerprint_changes_on_file_added(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _write(root / "x.txt", "hello")
            fp1 = compute_fingerprint(root)
            _write(root / "y.txt", "world")
            fp2 = compute_fingerprint(root)
            self.assertNotEqual(fp1, fp2)

    def test_fingerprint_changes_on_file_removed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _write(root / "x.txt", "hello")
            _write(root / "y.txt", "world")
            fp1 = compute_fingerprint(root)
            (root / "y.txt").unlink()
            fp2 = compute_fingerprint(root)
            self.assertNotEqual(fp1, fp2)

    # -- is_stale -------------------------------------------------------------

    def test_is_stale_false_after_save_true_after_touch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            path = root / "x.txt"
            _write(path, "hello world")
            fingerprint = compute_fingerprint(root)
            retriever = LexicalRetriever()
            retriever.index(load_documents(root))
            save_index(retriever, root, fingerprint, "lexical", "0.2.0")

            loaded = load_index(root)
            self.assertIsNotNone(loaded)
            _retriever, meta = loaded
            self.assertFalse(is_stale(root, meta))

            _bump_mtime(path)
            self.assertTrue(is_stale(root, meta))

    # -- hyperparams meta + is_stale(params) -----------------------------------

    def test_save_index_meta_gains_blocks_only_when_supplied(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _write(root / "x.txt", "hello world")
            fingerprint = compute_fingerprint(root)
            retriever = LexicalRetriever()
            retriever.index(load_documents(root))
            save_index(
                retriever, root, fingerprint, "lexical", "0.6.0",
                params={"code_chars": 400, "unrelated": 1},
                corpus_stats={"mean_chunk_tokens": 42},
                loader_kw={"extensions": frozenset({".py", ".md"})},
            )
            _retriever, meta = load_index(root)
            self.assertEqual(meta["hyperparams"], {"code_chars": 400})
            self.assertEqual(meta["corpus_stats"], {"mean_chunk_tokens": 42})
            self.assertEqual(sorted(meta["loader_kw"]["extensions"]), [".md", ".py"])

    def test_save_index_omits_blocks_when_not_supplied(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _write(root / "x.txt", "hello world")
            fingerprint = compute_fingerprint(root)
            retriever = LexicalRetriever()
            retriever.index(load_documents(root))
            save_index(retriever, root, fingerprint, "lexical", "0.6.0")
            _retriever, meta = load_index(root)
            self.assertNotIn("hyperparams", meta)
            self.assertNotIn("corpus_stats", meta)
            self.assertNotIn("loader_kw", meta)

    def test_is_stale_true_on_changed_relevant_param_same_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _write(root / "x.txt", "hello world")
            fingerprint = compute_fingerprint(root)
            retriever = LexicalRetriever()
            retriever.index(load_documents(root))
            save_index(
                retriever, root, fingerprint, "lexical", "0.6.0",
                params={"code_chars": 400},
            )
            _retriever, meta = load_index(root)
            self.assertFalse(is_stale(root, meta, params={"code_chars": 400}))
            self.assertTrue(is_stale(root, meta, params={"code_chars": 1200}))

    def test_is_stale_params_none_ignores_hyperparams(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _write(root / "x.txt", "hello world")
            fingerprint = compute_fingerprint(root)
            retriever = LexicalRetriever()
            retriever.index(load_documents(root))
            save_index(
                retriever, root, fingerprint, "lexical", "0.6.0",
                params={"code_chars": 400},
            )
            _retriever, meta = load_index(root)
            # A changed hyperparam is invisible when params=None (default):
            # fingerprint-only behavior, unchanged from before this feature.
            self.assertFalse(is_stale(root, meta))

    def test_is_stale_pre_upgrade_meta_stale_under_any_params(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _write(root / "x.txt", "hello world")
            fingerprint = compute_fingerprint(root)
            retriever = LexicalRetriever()
            retriever.index(load_documents(root))
            save_index(retriever, root, fingerprint, "lexical", "0.6.0")  # no params
            _retriever, meta = load_index(root)
            self.assertNotIn("hyperparams", meta)
            self.assertFalse(is_stale(root, meta))  # params=None: fingerprint-only
            self.assertTrue(is_stale(root, meta, params={"code_chars": 400}))

    def test_relevant_params_excludes_bm25_k1_for_turbovec(self) -> None:
        self.assertEqual(
            relevant_params("turbovec", {"bm25_k1": 1.2, "model_name": "x"}),
            {"model_name": "x"},
        )

    def test_is_stale_true_on_changed_bm25_k1_same_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _write(root / "x.txt", "hello world")
            fingerprint = compute_fingerprint(root)
            retriever = LexicalRetriever(bm25_k1=1.2)
            retriever.index(load_documents(root))
            save_index(
                retriever, root, fingerprint, "lexical", "0.6.0",
                params={"bm25_k1": 1.2},
            )
            _retriever, meta = load_index(root)
            self.assertEqual(meta["hyperparams"], {"bm25_k1": 1.2})
            self.assertFalse(is_stale(root, meta, params={"bm25_k1": 1.2}))
            self.assertTrue(is_stale(root, meta, params={"bm25_k1": 1.8}))

    def test_relevant_params_includes_chunking_keys_for_every_retriever(self) -> None:
        for name in ("lexical", "turbovec", "pi-serini", "hybrid", "treesitter"):
            with self.subTest(name=name):
                self.assertEqual(
                    relevant_params(name, {"code_chars": 1200, "unrelated_key": 1}),
                    {"code_chars": 1200},
                )

    def test_loader_kw_from_meta_rehydrates_frozensets(self) -> None:
        meta = {
            "loader_kw": {
                "extensions": [".py", ".md"],
                "exclude_dirs": [".git"],
                "include_basenames": ["readme"],
                "max_bytes": 500,
            }
        }
        result = loader_kw_from_meta(meta)
        self.assertEqual(result["extensions"], frozenset({".py", ".md"}))
        self.assertEqual(result["exclude_dirs"], frozenset({".git"}))
        self.assertEqual(result["include_basenames"], frozenset({"readme"}))
        self.assertEqual(result["max_bytes"], 500)  # not a frozenset key: passed through

    def test_loader_kw_from_meta_empty_when_no_loader_kw_block(self) -> None:
        self.assertEqual(loader_kw_from_meta({}), {})

    def test_loader_kw_round_trips_through_save_and_load(self) -> None:
        # T-S1: a frozenset extensions loader_kw survives
        # save_index -> load_index -> loader_kw_from_meta unchanged.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _write(root / "x.txt", "hello world")
            loader_kw = {"extensions": frozenset({".py", ".md"})}
            fingerprint = compute_fingerprint(root, **loader_kw)
            retriever = LexicalRetriever()
            retriever.index(load_documents(root, **loader_kw))
            save_index(
                retriever, root, fingerprint, "lexical", "0.7.0", loader_kw=loader_kw
            )
            _retriever, meta = load_index(root)
            rehydrated = loader_kw_from_meta(meta)
            self.assertEqual(rehydrated, loader_kw)

    def test_is_stale_no_kwargs_stable_with_non_default_extensions(self) -> None:
        # T-S2 (C3 regression): a non-default `extensions` loader_kw
        # persisted at index time must make `is_stale(root, meta)` (no
        # kwargs) return False repeatedly — it should rehydrate the loader
        # kwargs from meta rather than falling back to discover_files'
        # defaults, which would spuriously flag the persisted index stale.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _write(root / "note.dat", "asteroid belt lies between mars and jupiter")
            loader_kw = {"extensions": frozenset({".dat"})}
            fingerprint = compute_fingerprint(root, **loader_kw)
            retriever = LexicalRetriever()
            retriever.index(load_chunk_documents(root, **loader_kw))
            save_index(
                retriever, root, fingerprint, "lexical", "0.7.0", loader_kw=loader_kw
            )
            _retriever, meta = load_index(root)
            self.assertFalse(is_stale(root, meta))
            self.assertFalse(is_stale(root, meta))

    def test_is_stale_true_for_different_explicit_extensions(self) -> None:
        # T-S3: an explicit loader_kw that differs from what's persisted
        # changes the computed fingerprint, so is_stale must report True.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _write(root / "note.dat", "asteroid belt lies between mars and jupiter")
            loader_kw = {"extensions": frozenset({".dat"})}
            fingerprint = compute_fingerprint(root, **loader_kw)
            retriever = LexicalRetriever()
            retriever.index(load_chunk_documents(root, **loader_kw))
            save_index(
                retriever, root, fingerprint, "lexical", "0.7.0", loader_kw=loader_kw
            )
            _retriever, meta = load_index(root)
            self.assertTrue(
                is_stale(root, meta, extensions=frozenset({".txt"}))
            )

    # -- is_stale + extractors.needs_reextraction (T-S4) ----------------------

    def test_is_stale_false_when_no_pdf_manifest_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _write(root / "x.txt", "hello world")
            fingerprint = compute_fingerprint(root)
            retriever = LexicalRetriever()
            retriever.index(load_documents(root))
            save_index(retriever, root, fingerprint, "lexical", "0.7.0")
            _retriever, meta = load_index(root)
            self.assertFalse(is_stale(root, meta))

    def test_is_stale_true_for_backend_missing_manifest_entry_once_available(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _write(root / "x.txt", "hello world")
            fingerprint = compute_fingerprint(root)
            retriever = LexicalRetriever()
            retriever.index(load_documents(root))
            save_index(retriever, root, fingerprint, "lexical", "0.7.0")
            _retriever, meta = load_index(root)

            manifest_dir = extractors.extract_dir(root)
            manifest_dir.mkdir(parents=True)
            (manifest_dir / "manifest.json").write_text(
                '{"entries": {"doc.pdf": {"reason": "backend-missing"}}}',
                encoding="utf-8",
            )
            original = extractors.backend_available
            extractors.backend_available = lambda: True
            try:
                self.assertTrue(is_stale(root, meta))
            finally:
                extractors.backend_available = original

    def test_needs_reextraction_false_without_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(extractors.needs_reextraction(pathlib.Path(tmp)))

    # -- load_index -----------------------------------------------------------

    def test_load_index_none_on_missing_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "never-indexed"
            root.mkdir()
            self.assertIsNone(load_index(root))

    def test_load_index_none_on_corrupt_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _write(root / "x.txt", "hello")
            fingerprint = compute_fingerprint(root)
            retriever = LexicalRetriever()
            retriever.index(load_documents(root))
            save_index(retriever, root, fingerprint, "lexical", "0.2.0")

            directory = index_dir(root)
            (directory / "lexical.json").write_text("{not valid json", encoding="utf-8")
            self.assertIsNone(load_index(root))

    # -- per-retriever cache slots ---------------------------------------------

    def test_load_index_none_for_uncached_retriever_name(self) -> None:
        retriever = LexicalRetriever()
        retriever.index(load_documents(self.root))
        save_index(retriever, self.root, compute_fingerprint(self.root), "lexical", "0.2.0")
        # A lexical cache must not satisfy a request for a different retriever.
        self.assertIsNone(load_index(self.root, "turbovec"))
        self.assertIsNone(load_index(self.root, "hybrid"))
        self.assertIsNone(load_index(self.root, "pi-serini"))

    def test_save_and_load_reject_unknown_retriever_name(self) -> None:
        retriever = LexicalRetriever()
        retriever.index(load_documents(self.root))
        with self.assertRaises(ValueError):
            save_index(retriever, self.root, "fp", "not-a-retriever", "0.2.0")
        with self.assertRaises(ValueError):
            load_index(self.root, "not-a-retriever")

    def test_cached_retrievers_lists_saved_slots(self) -> None:
        self.assertEqual(cached_retrievers(self.root), {})
        retriever = LexicalRetriever()
        retriever.index(load_documents(self.root))
        save_index(retriever, self.root, compute_fingerprint(self.root), "lexical", "0.2.0")
        cached = cached_retrievers(self.root)
        self.assertEqual(list(cached), ["lexical"])
        self.assertEqual(cached["lexical"]["doc_count"], 3)

    def test_doc_count_is_chunks_and_file_count_is_distinct_files(self) -> None:
        """doc_count counts chunk-Documents (one per span); file_count
        counts distinct source files those chunks came from."""
        chunk_docs = load_chunk_documents(self.root)
        retriever = LexicalRetriever()
        retriever.index(chunk_docs)
        save_index(retriever, self.root, compute_fingerprint(self.root), "lexical", "0.2.0")

        directory = index_dir(self.root)
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["doc_count"], len(chunk_docs))
        self.assertEqual(meta["file_count"], 3)  # a.txt, b.txt, sub/c.md
        self.assertGreaterEqual(meta["doc_count"], meta["file_count"])

    def test_lexical_ctx_shares_the_lexical_slot(self) -> None:
        retriever = LexicalRetriever()
        retriever.index(load_documents(self.root))
        save_index(retriever, self.root, compute_fingerprint(self.root), "lexical+ctx", "0.2.0")
        # Same files as lexical, so the slot reports the ctx name and a
        # plain lexical load still round-trips it.
        self.assertEqual(list(cached_retrievers(self.root)), ["lexical+ctx"])
        self.assertIsNotNone(load_index(self.root, "lexical"))

    def test_treesitter_round_trip_search_equality_and_context(self) -> None:
        """TreeSitterRetriever needs no optional extras (only the ast_chunker
        loader does), so this exercises the cache round-trip with inline
        Documents carrying a context breadcrumb."""
        docs = [
            Document(
                "d1", "def baz(self):\n    return self.value\n",
                source_path="pkg/bar.py", start_line=10, end_line=11,
                context="Bar.baz",
            ),
            Document(
                "d2", "def qux():\n    return 42\n",
                source_path="pkg/other.py", start_line=1, end_line=2,
            ),
        ]
        retriever = TreeSitterRetriever()
        retriever.index(docs)
        data = retriever.to_dict()
        json.dumps(data)  # must be JSON-safe
        self.assertEqual(data["units"][0]["context"], "Bar.baz")
        self.assertEqual(data["units"][1]["context"], "")

        save_index(retriever, self.root, compute_fingerprint(self.root), "treesitter", "0.2.0")
        loaded = load_index(self.root, "treesitter")
        self.assertIsNotNone(loaded)
        restored, _meta = loaded
        self.assertIsInstance(restored, TreeSitterRetriever)
        query = "baz self value"
        self.assertEqual(retriever.search(query, top_k=2), restored.search(query, top_k=2))
        hit = restored.search_detailed(query, top_k=1)[0]
        self.assertEqual(hit.context, "Bar.baz")

    @unittest.skipUnless(_TURBOVEC_INSTALLED, "turbovec not installed")
    def test_turbovec_round_trip_search_equality(self) -> None:
        docs = load_documents(self.root)
        retriever = TurbovecRetriever()
        retriever.index(docs)
        save_index(retriever, self.root, compute_fingerprint(self.root), "turbovec", "0.2.0")
        loaded = load_index(self.root, "turbovec")
        self.assertIsNotNone(loaded)
        restored, _meta = loaded
        query = "what carries data between networks"
        self.assertEqual(retriever.search(query, top_k=3), restored.search(query, top_k=3))

    @unittest.skipUnless(_TURBOVEC_INSTALLED, "turbovec not installed")
    def test_hybrid_round_trip_search_equality(self) -> None:
        docs = load_documents(self.root)
        retriever = HybridRetriever()
        retriever.index(docs)
        save_index(retriever, self.root, compute_fingerprint(self.root), "hybrid", "0.2.0")
        loaded = load_index(self.root, "hybrid")
        self.assertIsNotNone(loaded)
        restored, _meta = loaded
        query = "what carries data between networks"
        self.assertEqual(retriever.search(query, top_k=3), restored.search(query, top_k=3))

    @unittest.skipUnless(_PYSERINI_INSTALLED, "pyserini not installed")
    def test_pi_serini_round_trip_search_equality(self) -> None:
        from retrieval.retrievers import PiSeriniRetriever

        docs = load_documents(self.root)
        retriever = PiSeriniRetriever(index_path=index_dir(self.root) / "lucene")
        retriever.index(docs)
        save_index(retriever, self.root, compute_fingerprint(self.root), "pi-serini", "0.2.0")
        loaded = load_index(self.root, "pi-serini")
        self.assertIsNotNone(loaded)
        restored, _meta = loaded
        query = "what carries data between networks"
        self.assertEqual(retriever.search(query, top_k=3), restored.search(query, top_k=3))

    # -- project_key / cache_base_dir ------------------------------------------

    def test_project_key_differs_per_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root_a = pathlib.Path(tmp) / "a"
            root_b = pathlib.Path(tmp) / "b"
            root_a.mkdir()
            root_b.mkdir()
            self.assertNotEqual(project_key(root_a), project_key(root_b))

    def test_retrieval_index_dir_override_honored(self) -> None:
        with tempfile.TemporaryDirectory() as override_dir:
            os.environ["RETRIEVAL_INDEX_DIR"] = override_dir
            self.assertEqual(cache_base_dir(), pathlib.Path(override_dir))
            with tempfile.TemporaryDirectory() as tmp:
                root = pathlib.Path(tmp)
                _write(root / "x.txt", "hello")
                directory = index_dir(root)
                self.assertTrue(str(directory).startswith(override_dir))

    def test_index_dir_defaults_to_in_project_root_without_override(self) -> None:
        old_env = os.environ.pop("RETRIEVAL_INDEX_DIR", None)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = pathlib.Path(tmp) / "project"
                root.mkdir()
                self.assertIsNone(cache_base_dir())
                self.assertEqual(index_dir(root), root.resolve() / ".agentic-retrieval")
        finally:
            if old_env is not None:
                os.environ["RETRIEVAL_INDEX_DIR"] = old_env

    def test_discover_files_excludes_default_cache_dir(self) -> None:
        """The in-root default cache dir must never feed back into discovery
        (avoids indexing the cache's own lexical.json/meta.json)."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _write(root / "a.txt", "hello world")
            _write(root / ".agentic-retrieval" / "lexical.json", "{}")
            _write(root / ".agentic-retrieval" / "meta.json", "{}")

            found = list(discover_files(root))
            self.assertTrue(any(p.name == "a.txt" for p in found))
            self.assertFalse(any(".agentic-retrieval" in p.parts for p in found))


class TestMetaOnlyFreshness(unittest.TestCase):
    def setUp(self) -> None:
        self._project_tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._project_tmp.name)
        _write(self.root / "a.txt", "routers forward packets between networks")
        _write(self.root / "b.txt", "photosynthesis converts sunlight")
        self._cache_tmp = tempfile.TemporaryDirectory()
        self._old_env = os.environ.get("RETRIEVAL_INDEX_DIR")
        os.environ["RETRIEVAL_INDEX_DIR"] = self._cache_tmp.name

    def tearDown(self) -> None:
        if self._old_env is None:
            os.environ.pop("RETRIEVAL_INDEX_DIR", None)
        else:
            os.environ["RETRIEVAL_INDEX_DIR"] = self._old_env
        self._cache_tmp.cleanup()
        self._project_tmp.cleanup()

    def _save_lexical(self, name: str = "lexical") -> None:
        retriever = LexicalRetriever()
        retriever.index(load_chunk_documents(self.root))
        save_index(retriever, self.root, compute_fingerprint(self.root), name, "0.0.0")

    def test_read_meta_matches_load_index_meta(self) -> None:
        self.assertIsNone(read_meta(self.root, "lexical"))
        self._save_lexical("lexical+ctx")
        loaded = load_index(self.root, "lexical")
        assert loaded is not None
        self.assertEqual(read_meta(self.root, "lexical"), loaded[1])
        self.assertEqual(read_meta(self.root, "lexical")["retriever_name"], "lexical+ctx")

    def test_read_meta_none_on_corrupt_meta(self) -> None:
        self._save_lexical()
        (index_dir(self.root) / "meta.json").write_text("{nope", encoding="utf-8")
        self.assertIsNone(read_meta(self.root, "lexical"))

    def test_cache_is_loadable_true_for_fresh_lexical(self) -> None:
        self._save_lexical()
        self.assertTrue(cache_is_loadable(self.root, "lexical"))

    def _scenarios(self):
        directory = index_dir(self.root)
        data_path = directory / "lexical.json"

        def delete():
            data_path.unlink()

        def empty():
            data_path.write_text("", encoding="utf-8")

        def garbage():
            data_path.write_text("{not valid json", encoding="utf-8")

        def old_schema():
            data = json.loads(data_path.read_text(encoding="utf-8"))
            data["schema"] = 2
            data_path.write_text(json.dumps(data), encoding="utf-8")

        def meta_only():
            data_path.unlink()

        return {"deleted": delete, "empty": empty, "garbage": garbage,
                "old_schema": old_schema, "meta_only": meta_only}

    def test_cache_is_loadable_false_cases(self) -> None:
        for label, mutate in self._scenarios().items():
            with self.subTest(case=label):
                self._save_lexical()
                mutate()
                self.assertFalse(cache_is_loadable(self.root, "lexical"))

    def test_cache_is_loadable_parity_with_load_index(self) -> None:
        for label, mutate in self._scenarios().items():
            with self.subTest(case=label):
                self._save_lexical()
                mutate()
                meta_ok = read_meta(self.root, "lexical") is not None
                self.assertEqual(
                    meta_ok and cache_is_loadable(self.root, "lexical"),
                    load_index(self.root, "lexical") is not None,
                )

    def _write_turbovec(self, schema: int) -> None:
        directory = index_dir(self.root)
        directory.mkdir(parents=True, exist_ok=True)
        payload = {"schema": schema, "model_name": "m", "bit_width": 4,
                   "docids": [], "units": [], "vectors": []}
        (directory / "turbovec.json").write_text(json.dumps(payload), encoding="utf-8")

    def test_cache_is_loadable_turbovec_respects_extras(self) -> None:
        self._write_turbovec(TurbovecRetriever.SCHEMA_VERSION)
        target = "retrieval.persistence.importlib.util.find_spec"
        with mock.patch(target, return_value=None):
            self.assertFalse(cache_is_loadable(self.root, "turbovec"))
        with mock.patch(target, return_value=object()):
            self.assertTrue(cache_is_loadable(self.root, "turbovec"))
        self._write_turbovec(2)
        with mock.patch(target, return_value=object()):
            self.assertTrue(cache_is_loadable(self.root, "turbovec"))
        self._write_turbovec(1)
        with mock.patch(target, return_value=object()):
            self.assertFalse(cache_is_loadable(self.root, "turbovec"))

    def test_cache_is_loadable_hybrid_schemas(self) -> None:
        directory = index_dir(self.root)
        directory.mkdir(parents=True, exist_ok=True)
        target = "retrieval.persistence.importlib.util.find_spec"
        for schema, expected in ((2, False), (3, True), (4, True), (5, False)):
            (directory / "hybrid.json").write_text(json.dumps({"schema": schema}), encoding="utf-8")
            with mock.patch(target, return_value=object()):
                self.assertEqual(cache_is_loadable(self.root, "hybrid"), expected, schema)

    def test_cache_is_loadable_pi_serini_checks_lucene_dir(self) -> None:
        directory = index_dir(self.root)
        directory.mkdir(parents=True, exist_ok=True)
        lucene = directory / "lucene"
        lucene.mkdir()
        target = "retrieval.persistence.importlib.util.find_spec"

        def write(index_path) -> None:
            payload = {"schema": 2, "k1": 0.9, "b": 0.4, "index_dir": index_path,
                       "docids": [], "units": []}
            (directory / "pi-serini.json").write_text(json.dumps(payload), encoding="utf-8")

        with mock.patch(target, return_value=object()):
            write(str(lucene))
            self.assertTrue(cache_is_loadable(self.root, "pi-serini"))
            write(str(directory / "missing"))
            self.assertFalse(cache_is_loadable(self.root, "pi-serini"))
            write(None)
            self.assertFalse(cache_is_loadable(self.root, "pi-serini"))

    def test_is_stale_fingerprint_memo_computes_once(self) -> None:
        self._save_lexical()
        meta = read_meta(self.root, "lexical")
        assert meta is not None
        memo: dict = {}
        with mock.patch(
            "retrieval.persistence.compute_fingerprint", wraps=compute_fingerprint
        ) as spy:
            self.assertFalse(is_stale(self.root, meta, fingerprint_memo=memo))
            self.assertFalse(is_stale(self.root, meta, fingerprint_memo=memo))
            self.assertEqual(spy.call_count, 1)
            is_stale(self.root, meta, fingerprint_memo=memo, extensions=frozenset({".txt"}))
            self.assertEqual(spy.call_count, 2)


class TestAgentSidecarFingerprint(unittest.TestCase):
    """Coverage for compute_fingerprint's agent-sidecar-revision mixin (T:
    ``extractors.agent_sidecar_revision``) — an agent-authored transcript
    (not pypdf) must factor into staleness even when the source PDF's own
    bytes/mtime are unchanged, while a corpus with no agent entries
    fingerprints byte-identically to the pre-0.9.0 format."""

    def setUp(self) -> None:
        extractors.clear_process_cache()

    def test_fingerprint_byte_identical_when_no_agent_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _write(root / "a.txt", "hello world")
            pdf_path = root / "doc.pdf"
            pdf_path.write_bytes(b"%PDF-1.4\nnot a real body")
            fp = compute_fingerprint(root)

            digest = hashlib.sha256()
            for file_path in discover_files(root):
                rel = file_path.relative_to(root).as_posix()
                stat = file_path.stat()
                digest.update(f"{rel}|{stat.st_size}|{stat.st_mtime_ns}\n".encode("utf-8"))
            self.assertEqual(fp, digest.hexdigest())

    def test_fingerprint_changes_after_agent_registration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pdf_path = root / "doc.pdf"
            pdf_path.write_bytes(b"%PDF-1.4\nnot a real body")
            fp_before = compute_fingerprint(root)
            extractors.register_sidecar(root, pdf_path, "hand-authored transcript")
            fp_after = compute_fingerprint(root)
            self.assertNotEqual(fp_before, fp_after)

    def test_fingerprint_stable_when_same_transcript_reregistered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pdf_path = root / "doc.pdf"
            pdf_path.write_bytes(b"%PDF-1.4\nnot a real body")
            extractors.register_sidecar(root, pdf_path, "hand-authored transcript")
            fp1 = compute_fingerprint(root)
            extractors.register_sidecar(root, pdf_path, "hand-authored transcript")
            fp2 = compute_fingerprint(root)
            self.assertEqual(fp1, fp2)

    def test_fingerprint_reverts_when_agent_entry_replaced_by_pypdf_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pdf_path = root / "doc.pdf"
            pdf_path.write_bytes(b"%PDF-1.4\nnot a real body")
            fp_no_manifest = compute_fingerprint(root)
            extractors.register_sidecar(root, pdf_path, "hand-authored transcript")
            fp_agent = compute_fingerprint(root)
            self.assertNotEqual(fp_no_manifest, fp_agent)

            # Simulate a pypdf-authored entry superseding the agent entry
            # (e.g. via 'extract --force'): the fingerprint no longer mixes
            # in a sidecar revision, reverting to the pre-agent base line.
            manifest = extractors.load_manifest(root)
            old_entry = manifest["entries"]["doc.pdf"]
            manifest["entries"]["doc.pdf"] = {
                "sha256": old_entry["sha256"],
                "extractor_version": extractors.EXTRACTOR_VERSION,
                "sidecar": old_entry["sidecar"],
                "sidecar_bytes": old_entry["sidecar_bytes"],
                "pages": 0,
                "status": "stub",
                "reason": "backend-missing",
                "truncated": False,
            }
            extractors.save_manifest(root, manifest)
            fp_reverted = compute_fingerprint(root)
            self.assertEqual(fp_reverted, fp_no_manifest)

    def test_is_stale_true_after_agent_registration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pdf_path = root / "doc.pdf"
            pdf_path.write_bytes(b"%PDF-1.4\nnot a real body")
            fingerprint = compute_fingerprint(root)
            retriever = LexicalRetriever()
            retriever.index(load_chunk_documents(root))
            save_index(retriever, root, fingerprint, "lexical", "0.9.0")
            _retriever, meta = load_index(root)
            self.assertFalse(is_stale(root, meta))

            extractors.register_sidecar(root, pdf_path, "hand-authored transcript")
            self.assertTrue(is_stale(root, meta))

    def test_is_stale_false_after_reindex_following_registration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pdf_path = root / "doc.pdf"
            pdf_path.write_bytes(b"%PDF-1.4\nnot a real body")
            extractors.register_sidecar(root, pdf_path, "hand-authored transcript")
            fingerprint = compute_fingerprint(root)
            retriever = LexicalRetriever()
            retriever.index(load_chunk_documents(root))
            save_index(retriever, root, fingerprint, "lexical", "0.9.0")
            _retriever, meta = load_index(root)
            self.assertFalse(is_stale(root, meta))

    def test_no_pdf_loader_kw_ignores_agent_entries(self) -> None:
        # An explicit loader_kw that excludes PDFs from discover_files
        # (e.g. --no-pdf) never reaches compute_fingerprint's extractable-
        # suffix branch, so an agent entry has no effect on the fingerprint.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _write(root / "a.txt", "hello world")
            pdf_path = root / "doc.pdf"
            pdf_path.write_bytes(b"%PDF-1.4\nnot a real body")
            loader_kw = {"extensions": frozenset({".txt"})}
            fp_before = compute_fingerprint(root, **loader_kw)
            extractors.register_sidecar(root, pdf_path, "hand-authored transcript")
            fp_after = compute_fingerprint(root, **loader_kw)
            self.assertEqual(fp_before, fp_after)

    def test_fingerprint_changes_after_registering_png_transcript(self) -> None:
        # Agent-only media (no machine extractor) mixes an agent sidecar
        # revision into the fingerprint the same way a PDF does.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            png_path = root / "diagram.png"
            png_path.write_bytes(b"not a real png payload")
            fp_before = compute_fingerprint(root)
            extractors.register_sidecar(root, png_path, "A diagram of three boxes.")
            fp_after = compute_fingerprint(root)
            self.assertNotEqual(fp_before, fp_after)


if __name__ == "__main__":
    unittest.main()


class TestEmbeddingSeedAndBinaryVectors(unittest.TestCase):
    def setUp(self) -> None:
        self._project_tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._project_tmp.name)
        _write(self.root / "a.txt", "alpha")
        self._cache_tmp = tempfile.TemporaryDirectory()
        self._old_env = os.environ.get("RETRIEVAL_INDEX_DIR")
        os.environ["RETRIEVAL_INDEX_DIR"] = self._cache_tmp.name
        self.addCleanup(self._project_tmp.cleanup)
        self.addCleanup(self._cache_tmp.cleanup)
        self.addCleanup(self._restore_env)

    def _restore_env(self) -> None:
        if self._old_env is None:
            os.environ.pop("RETRIEVAL_INDEX_DIR", None)
        else:
            os.environ["RETRIEVAL_INDEX_DIR"] = self._old_env

    def _put(self, name: str, text: str) -> None:
        directory = index_dir(self.root)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / name).write_text(text, encoding="utf-8")

    def test_seed_none_without_cache(self) -> None:
        self.assertIsNone(load_embedding_seed(self.root))

    def test_seed_from_turbovec_json(self) -> None:
        payload = {"schema": 3, "model_name": "m", "text_sha256": ["h"], "vectors": {}}
        self._put("turbovec.json", json.dumps(payload))
        self.assertEqual(load_embedding_seed(self.root), payload)

    def test_seed_skips_v2_without_parsing_body(self) -> None:
        self._put("turbovec.json", '{"schema": 2, "model_name": "m", GARBAGE')
        self.assertIsNone(load_embedding_seed(self.root))

    def test_seed_falls_back_to_hybrid_dense(self) -> None:
        dense = {"schema": 3, "model_name": "m", "text_sha256": ["h"], "vectors": {}}
        self._put("hybrid.json", json.dumps({"schema": 4, "dense": dense}))
        self.assertEqual(load_embedding_seed(self.root), dense)

    def test_seed_prefer_selects_retriever_and_yields_both(self) -> None:
        tv = {"schema": 3, "model_name": "tv", "text_sha256": ["h"], "vectors": {}}
        dense = {"schema": 3, "model_name": "hy", "text_sha256": ["h"], "vectors": {}}
        self._put("turbovec.json", json.dumps(tv))
        self._put("hybrid.json", json.dumps({"schema": 4, "dense": dense}))
        turbovec, hybrid = (index_dir(self.root) / f"{n}.json" for n in ("turbovec", "hybrid"))
        for path in (turbovec, hybrid):  # same age: *prefer* decides
            os.utime(path, ns=(10**9, 10**9))
        self.assertEqual(load_embedding_seed(self.root), tv)
        self.assertEqual(load_embedding_seed(self.root, "hybrid"), dense)
        self.assertEqual(list(iter_embedding_seeds(self.root, "hybrid")), [dense, tv])
        os.utime(turbovec, ns=(2 * 10**9, 2 * 10**9))  # newer wins over *prefer*
        self.assertEqual(list(iter_embedding_seeds(self.root, "hybrid")), [tv, dense])

    def test_seed_corrupt_or_hashless_returns_none(self) -> None:
        self._put("turbovec.json", '{"schema": 3, "model_name": "m", broken')
        self._put("hybrid.json", json.dumps({"schema": 4, "dense": {"schema": 3}}))
        self.assertIsNone(load_embedding_seed(self.root))

    @unittest.skipUnless(_NUMPY_INSTALLED, "numpy not installed")
    def test_save_load_round_trip_returns_ndarray(self) -> None:
        with mock.patch.object(
            TurbovecRetriever, "_require_backends", return_value=(_FakeST, _FakeTQI)
        ):
            r = TurbovecRetriever(model_name="m")
            r.index(_chunk_docs([f"text {i}" for i in range(2000)]))
            save_index(r, self.root, "fp", "turbovec", "0.0.0")
            data = json.loads((index_dir(self.root) / "turbovec.json").read_text())
            self.assertIsInstance(data["vectors"], dict)
            restored, _meta = load_index(self.root, "turbovec")
        self.assertIs(type(restored._vectors), np.ndarray)
        self.assertEqual(restored._vectors.tobytes(), r._vectors.tobytes())

    @unittest.skipUnless(_NUMPY_INSTALLED, "numpy not installed")
    def test_v2_turbovec_json_loads_via_load_index(self) -> None:
        vecs = np.random.default_rng(0).standard_normal((3, _DIM)).astype(np.float32)
        units = [
            {"docid": f"f:{i}", "source_path": "f", "start_line": i, "end_line": i, "context": None}
            for i in range(3)
        ]
        v2 = {"schema": 2, "model_name": "m", "bit_width": 4,
              "docids": [u["docid"] for u in units], "units": units, "vectors": vecs.tolist()}
        self._put("turbovec.json", json.dumps(v2))
        self._put("turbovec.meta.json", json.dumps({"fingerprint": "fp"}))
        with mock.patch.object(
            TurbovecRetriever, "_require_backends", return_value=(_FakeST, _FakeTQI)
        ):
            loaded = load_index(self.root, "turbovec")
        self.assertIsNotNone(loaded)
        self.assertIsNone(loaded[0]._text_hashes)
        self.assertIs(type(loaded[0]._vectors), np.ndarray)

    @unittest.skipUnless(
        _NUMPY_INSTALLED and os.environ.get("RETRIEVAL_PERF_TESTS"),
        "set RETRIEVAL_PERF_TESTS=1 (needs numpy) to run the 64k-chunk load benchmark",
    )
    def test_64k_chunk_cache_loads_under_5s(self) -> None:
        import time

        n, dim = 63_714, 384
        vecs = np.random.default_rng(1).standard_normal((n, dim)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        docids = [f"f{i}.py:1-2" for i in range(n)]
        units = [{"docid": d, "source_path": d.split(":")[0], "start_line": 1,
                  "end_line": 2, "context": None} for d in docids]
        backends = [(_FakeST, _FakeTQI)]
        if _TURBOVEC_INSTALLED:
            from turbovec import TurboQuantIndex

            backends.append((_FakeST, TurboQuantIndex))
        for backend in backends:
            with mock.patch.object(TurbovecRetriever, "_require_backends", return_value=backend):
                r = TurbovecRetriever(model_name="m")
                r._docids, r._units, r._vectors = docids, units, vecs
                r._text_hashes = [hashlib.sha256(d.encode()).hexdigest() for d in docids]
                r._index = object()
                save_index(r, self.root, "fp", "turbovec", "0.0.0")
                start = time.perf_counter()
                loaded = load_index(self.root, "turbovec")
                elapsed = time.perf_counter() - start
            print(f"64k load with {backend[1].__name__}: {elapsed:.2f}s")
            self.assertIsNotNone(loaded)
            self.assertIs(type(loaded[0]._vectors), np.ndarray)
            self.assertLess(elapsed, 5.0)
