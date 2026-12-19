"""Regression tests for embedding-seed reuse in TurbovecRetriever.

Pins behaviours that the main embedding-reuse tests leave unguarded: the
dimension-drift fallback, whole-text hashing, the little-endian float32 wire
format, strict payload validation, corrupt-candidate fall-through, backend
arguments, the empty corpus, legacy-schema probing and CLI seed preference.
Numpy-backed tests use the same fake embedder as test_retrievers.py and skip
without numpy; the last class needs no numpy.
"""

import base64
import hashlib
import json
import os
import pathlib
import struct
import sys
import tempfile
import unittest

_ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from unittest import mock  # noqa: E402

from test_retrievers import _DIM, _NUMPY_INSTALLED, _chunk_docs, _FakeST, _FakeTQI  # noqa: E402

from retrieval import cli, persistence  # noqa: E402
from retrieval.persistence import index_dir, load_embedding_seed  # noqa: E402
from retrieval.retrievers import TurbovecRetriever  # noqa: E402

if _NUMPY_INSTALLED:
    import numpy as np


class _HalfDimST(_FakeST):
    """Same text -> vector mapping as _FakeST, truncated to half the dimension."""

    def encode(self, texts, **kw):
        return super().encode(texts, **kw)[:, : _DIM // 2]


@unittest.skipUnless(_NUMPY_INSTALLED, "numpy not installed")
class TestSeedReuseGaps(unittest.TestCase):
    def setUp(self) -> None:
        _FakeST.encode_calls = []
        patcher = mock.patch.object(
            TurbovecRetriever, "_require_backends", return_value=(_FakeST, _FakeTQI)
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _build(self, texts, seed=None, **kw):
        retriever = TurbovecRetriever(model_name="m", **kw)
        if seed is not None:
            retriever.set_embedding_seed(lambda: seed)
        retriever.index(_chunk_docs(texts))
        return retriever

    def test_dimension_drift_reencodes_every_unique_text_once(self) -> None:
        seed = self._build(["a", "b"]).to_dict()
        with mock.patch.object(
            TurbovecRetriever, "_require_backends", return_value=(_HalfDimST, _FakeTQI)
        ):
            _HalfDimST.encode_calls = []
            drifted = self._build(["a", "new", "b", "new"], seed)
            fresh = self._build(["a", "new", "b", "new"])
        self.assertEqual(drifted._vectors.shape, (4, _DIM // 2))
        self.assertEqual(drifted._vectors.tobytes(), fresh._vectors.tobytes())
        # The final encode covers each unique text once, in first-seen order.
        self.assertEqual(_HalfDimST.encode_calls[-1], ["a", "new", "b"])
        self.assertEqual(drifted._reuse_stats, {"reused": 0, "encoded": 3})

    def test_seed_with_more_hashes_than_rows_is_ignored(self) -> None:
        seed = self._build(["a", "b"]).to_dict()
        ghost = hashlib.sha256(b"c").hexdigest()
        padded = dict(seed, text_sha256=seed["text_sha256"] + [ghost])
        retriever = self._build(["c"], padded)
        self.assertEqual(retriever._reuse_stats, {"reused": 0, "encoded": 1})

    def test_from_dict_rejects_row_docid_mismatch(self) -> None:
        good = self._build(["a", "b"]).to_dict()
        bad = {k: v for k, v in good.items() if k != "text_sha256"}
        bad.update(docids=good["docids"][:1], units=good["units"][:1])
        with self.assertRaises(ValueError):
            TurbovecRetriever.from_dict(bad)

    def test_wire_format_is_little_endian_float32(self) -> None:
        payload = TurbovecRetriever._encode_vectors(np.array([[1.0, -2.5]], dtype=np.float32))
        self.assertEqual(base64.b64decode(payload["data"]), struct.pack("<2f", 1.0, -2.5))

    def test_key_covers_whole_text(self) -> None:
        prefix = "x" * 5000
        seed = self._build([prefix + "1"]).to_dict()
        _FakeST.encode_calls = []
        self._build([prefix + "2"], seed)
        self.assertEqual(_FakeST.encode_calls, [[prefix + "2"]])

    def test_corrupt_first_candidate_falls_through(self) -> None:
        good = self._build(["a"]).to_dict()
        corrupt = dict(good, vectors=dict(good["vectors"], data="!!"))
        retriever = TurbovecRetriever(model_name="m")
        retriever.set_embedding_seed(lambda: iter([corrupt, good]))
        retriever.index(_chunk_docs(["a"]))
        self.assertEqual(retriever._reuse_stats, {"reused": 1, "encoded": 0})

    def test_non_base64_characters_rejected(self) -> None:
        good = self._build(["a"]).to_dict()
        vectors = dict(good["vectors"], data="!" + good["vectors"]["data"])
        with self.assertRaises(ValueError):
            TurbovecRetriever.from_dict(dict(good, vectors=vectors))

    def test_backend_arguments(self) -> None:
        seen = {}

        class RecordingST(_FakeST):
            def encode(self, texts, **kw):
                seen.update(kw)
                return super().encode(texts, **kw)

        index_factory = mock.Mock(side_effect=_FakeTQI)
        with mock.patch.object(
            TurbovecRetriever, "_require_backends", return_value=(RecordingST, index_factory)
        ):
            self._build(["a"], bit_width=3)
        self.assertTrue(seen["normalize_embeddings"])
        index_factory.assert_called_once_with(dim=_DIM, bit_width=3)

    def test_empty_corpus_with_encoder_that_drops_the_dimension(self) -> None:
        class RealisticST(_FakeST):
            """sentence-transformers returns shape (0,) for an empty batch."""

            def encode(self, texts, **kw):
                return super().encode(texts, **kw) if texts else np.zeros((0,), np.float32)

        with mock.patch.object(
            TurbovecRetriever, "_require_backends", return_value=(RealisticST, _FakeTQI)
        ):
            retriever = self._build([])
        self.assertEqual(retriever._vectors.shape, (0, _DIM))
        self.assertEqual(retriever.to_dict()["docids"], [])

    def test_empty_corpus(self) -> None:
        retriever = self._build([])
        self.assertEqual(retriever._vectors.shape, (0, _DIM))
        self.assertEqual(retriever._reuse_stats, {"reused": 0, "encoded": 0})


class TestSeedDiscoveryGaps(unittest.TestCase):
    def test_legacy_schema_body_is_never_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            os.environ, {"RETRIEVAL_INDEX_DIR": tmp}
        ):
            directory = index_dir(".")
            directory.mkdir(parents=True)
            (directory / "turbovec.json").write_text(
                json.dumps({"schema": 2, "text_sha256": ["h"]}), encoding="utf-8"
            )
            with mock.patch.object(persistence.json, "loads") as loads:
                self.assertIsNone(load_embedding_seed("."))
            loads.assert_not_called()

    def test_cli_seed_preference(self) -> None:
        root = pathlib.Path(".")
        cases = (("turbovec", lambda r: r), ("hybrid", lambda r: r._dense))
        for name, dense_of in cases:
            with self.subTest(retriever=name):
                provider = dense_of(cli._make_retriever(root, name))._seed_provider
                with mock.patch.object(
                    persistence, "_seed_from_file", side_effect=lambda path, *_: path.name
                ):
                    self.assertEqual(next(iter(provider())), name + ".json")


if __name__ == "__main__":
    unittest.main()
