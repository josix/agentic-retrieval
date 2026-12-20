"""Data/meta pairing, concurrent writers and malformed caches in persistence."""

import json
import os
import pathlib
import sys
import tempfile
import threading
import unittest

_ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from unittest import mock  # noqa: E402

from retrieval import cli, persistence  # noqa: E402
from retrieval.document import Document  # noqa: E402
from retrieval.persistence import (  # noqa: E402
    cache_is_loadable,
    index_dir,
    is_stale,
    load_index,
    read_meta,
    save_index,
)
from retrieval.retrievers import LexicalRetriever  # noqa: E402


def _lexical(text: str) -> LexicalRetriever:
    retriever = LexicalRetriever()
    retriever.index(
        [Document(docid="a.txt:1-1", text=text, source_path="a.txt", start_line=1, end_line=1)]
    )
    return retriever


class TestCachePairing(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name) / "project"
        self.root.mkdir()
        (self.root / "a.txt").write_text("old zebra", encoding="utf-8")
        cache = str(pathlib.Path(tmp.name) / "cache")
        env = mock.patch.dict(os.environ, {"RETRIEVAL_INDEX_DIR": cache})
        env.start()
        self.addCleanup(env.stop)
        sleep = mock.patch.object(persistence.time, "sleep")
        self.sleep = sleep.start()
        self.addCleanup(sleep.stop)
        self.dir = index_dir(self.root)

    def _save(self, text: str = "old zebra") -> None:
        save_index(_lexical(text), self.root, "fp", "lexical", "0")

    def test_matching_pair_loads(self) -> None:
        self._save()
        self.assertTrue(cache_is_loadable(self.root))
        self.assertIsNotNone(load_index(self.root))
        self.sleep.assert_not_called()

    def test_crash_between_data_and_meta_is_not_loadable(self) -> None:
        self._save()
        real = os.replace

        def killed_before_meta(src, dst):
            if "meta" in pathlib.Path(dst).name:
                raise KeyboardInterrupt
            real(src, dst)

        with mock.patch.object(persistence.os, "replace", killed_before_meta):
            with self.assertRaises(KeyboardInterrupt):
                self._save("other")
        self.assertFalse(cache_is_loadable(self.root))
        with mock.patch.object(LexicalRetriever, "from_dict") as from_dict:
            self.assertIsNone(load_index(self.root))
        from_dict.assert_not_called()

    def test_mismatch_is_detected_without_parsing_the_data_file(self) -> None:
        self._save()
        meta_path = self.dir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta_path.write_text(json.dumps(dict(meta, build_id="0")), encoding="utf-8")
        data_size = len((self.dir / "lexical.json").read_text(encoding="utf-8"))
        real, sizes = json.loads, []

        def loads(text, **kw):
            sizes.append(len(text))
            return real(text, **kw)

        with mock.patch.object(persistence.json, "loads", loads):
            self.assertIsNone(load_index(self.root))
        self.assertNotIn(data_size, sizes)

    def test_both_files_are_complete_before_either_is_replaced(self) -> None:
        self.dir.mkdir(parents=True)
        real, pending = os.replace, []

        def replace(src, dst):
            pending.append(len(list(self.dir.glob("*.tmp"))))
            real(src, dst)

        with mock.patch.object(persistence.os, "replace", replace):
            self._save()
        self.assertEqual(pending, [2, 1])

    def test_pair_without_ids_still_loads_but_one_sided_id_does_not(self) -> None:
        self._save()
        paths = [self.dir / "lexical.json", self.dir / "meta.json"]
        for i, path in enumerate(paths):
            data = json.loads(path.read_text(encoding="utf-8"))
            del data["build_id"]
            path.write_text(json.dumps(data), encoding="utf-8")
            both_removed = i == 1
            self.assertEqual(cache_is_loadable(self.root), both_removed)
            self.assertEqual(load_index(self.root) is not None, both_removed)

    def test_reader_retries_while_a_builder_is_between_its_writes(self) -> None:
        self._save()
        meta_path = self.dir / "meta.json"
        final = meta_path.read_text(encoding="utf-8")
        older = json.dumps(dict(json.loads(final), build_id="0"))
        self.sleep.side_effect = lambda _s: meta_path.write_text(final, encoding="utf-8")
        for check in (load_index, cache_is_loadable):
            meta_path.write_text(older, encoding="utf-8")
            self.assertTrue(check(self.root))

    def test_interleaved_builders_never_leave_a_wrong_fresh_cache(self) -> None:
        """A indexes the old text, then saves in between B's two writes."""
        a_loaded, b_wrote_data, a_done = (threading.Event() for _ in range(3))
        real_docs, real_replace = cli._documents_for, os.replace

        def docs(*args, **kw):
            result = real_docs(*args, **kw)
            if threading.current_thread().name == "A":
                a_loaded.set()
                b_wrote_data.wait(10)
            return result

        def replace(src, dst):
            if threading.current_thread().name == "B" and "meta" in pathlib.Path(dst).name:
                b_wrote_data.set()
                a_done.wait(10)
            real_replace(src, dst)

        def build():
            cli._build_and_save(self.root, "lexical")
            if threading.current_thread().name == "A":
                a_done.set()

        with mock.patch.object(cli, "_documents_for", docs), mock.patch.object(
            persistence.os, "replace", replace
        ):
            a, b = (threading.Thread(target=build, name=n) for n in "AB")
            a.start()
            self.assertTrue(a_loaded.wait(10))
            (self.root / "a.txt").write_text("new giraffe text", encoding="utf-8")
            b.start()
            a.join(20)
            b.join(20)
        # The dangerous state really occurred: meta alone looks fresh.
        self.assertFalse(is_stale(self.root, read_meta(self.root)))
        self.assertFalse(cache_is_loadable(self.root))
        healed = cli._load_or_rebuild(self.root, "lexical", False)
        self.assertIn("giraffe", json.dumps(healed.to_dict()))
        self.assertTrue(cache_is_loadable(self.root))

    def test_temp_names_are_unique_and_removed_on_failure(self) -> None:
        self.dir.mkdir(parents=True)
        names = []
        real = os.replace

        def replace(src, dst):
            names.append(str(src))
            real(src, dst)

        with mock.patch.object(persistence.os, "replace", replace):
            self._save()
            self._save()
        self.assertEqual(len(set(names)), 4)
        with mock.patch.object(persistence.os, "replace", side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                self._save()
        self.assertEqual(list(self.dir.glob("*.tmp")), [])

    def test_only_old_orphan_temp_files_are_swept(self) -> None:
        self.dir.mkdir(parents=True)
        old, running = self.dir / "lexical.json.x.tmp", self.dir / "lexical.json.y.tmp"
        for path in (old, running):
            path.write_text("", encoding="utf-8")
        os.utime(old, (1, 1))
        self._save()
        self.assertFalse(old.exists())
        self.assertTrue(running.exists())

    def test_wrong_typed_cache_is_unusable_not_an_error(self) -> None:
        self._save()
        path = self.dir / "lexical.json"
        good = json.loads(path.read_text(encoding="utf-8"))
        for key in good:
            for value in (None, 5, "x", [None], {"a": 1}):
                with self.subTest(key=key, value=value):
                    path.write_text(json.dumps({**good, key: value}), encoding="utf-8")
                    loaded = load_index(self.root)  # must not raise
                    if key in ("schema", "build_id"):
                        self.assertIsNone(loaded)
        path.write_text("[1]", encoding="utf-8")
        self.assertIsNone(load_index(self.root))


if __name__ == "__main__":
    unittest.main()
