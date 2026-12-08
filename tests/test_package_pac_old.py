import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from tools import package_pac_old as archive


class PackagePacOldTests(unittest.TestCase):
    def test_streaming_zip_hash_matches_actual_archive(self):
        raw = io.BytesIO()
        writer = archive.DigestWriter(raw)
        with archive.TensorZipFile(writer, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            with z.open('PAC_old/a.bin', 'w', force_zip64=True) as f:
                f.write(b'payload' * 1000)
        self.assertEqual(writer.digest.digest(), hashlib.sha256(raw.getvalue()).digest())
        with zipfile.ZipFile(io.BytesIO(raw.getvalue())) as z:
            self.assertEqual(z.read('PAC_old/a.bin'), b'payload' * 1000)
            self.assertEqual(z.getinfo('PAC_old/a.bin').compress_type, zipfile.ZIP_DEFLATED)

    def test_critical_and_unfinished_models_not_classified(self):
        recent = archive.ROOT / 'experiments/boundary_contrast_v1/r0/seed42/last_checkpoint.pt'
        self.assertIsNone(archive.classify(recent, archive.ROOT, {}))
        selected = archive.LEGACY / 'experiments/runs/main/best_model.pt'
        self.assertIsNone(archive.classify(selected, archive.LEGACY, {}))
        old = archive.ROOT / 'experiments/no_such_run/last_checkpoint.pt'
        self.assertIsNone(archive.classify(old, archive.ROOT, {}))
        self.assertIsNone(archive.classify(old, archive.ROOT, {str(old.resolve()): ['lock.json']}))

    def test_path_escape_rejected(self):
        with self.assertRaises(ValueError):
            archive.inside(archive.STAGE, archive.STAGE / '../outside.pt')

    def test_small_archive_is_standalone_and_originals_unchanged(self):
        with tempfile.TemporaryDirectory(prefix='pac_storage_test_') as temp:
            root = Path(temp) / 'journal'
            legacy = Path(temp) / 'legacy'
            root.mkdir()
            legacy.mkdir()
            run = root / 'experiments/old_suite/r0/seed42'
            run.mkdir(parents=True)
            checkpoint = run / 'last_checkpoint.pt'
            payload = b'checkpoint-content' * 1000
            checkpoint.write_bytes(payload)
            (run / 'result.json').write_text(json.dumps({'updates_completed': 10}), encoding='utf-8')
            with patch.multiple(archive, ROOT=root, LEGACY=legacy, STAGE=root/'PAC_old',
                                AUDIT=root/'audit', ARCHIVE=root/'PAC_old.zip'):
                with contextlib.redirect_stdout(io.StringIO()):
                    plan = archive.make_plan()
                    archive.pack(plan)
                result = archive.load(root / 'audit/verification.json')
                self.assertTrue(result['all_payloads_sha256_and_crc_verified'])
                self.assertEqual(result['source_files_deleted'], 0)
                self.assertEqual(checkpoint.read_bytes(), payload)
                self.assertTrue(os.path.samefile(checkpoint, root/'PAC_old/01_NLP_journal/experiments/old_suite/r0/seed42/last_checkpoint.pt'))
                with zipfile.ZipFile(root / 'PAC_old.zip') as z:
                    self.assertEqual(z.read('PAC_old/01_NLP_journal/experiments/old_suite/r0/seed42/last_checkpoint.pt'), payload)
                self.assertEqual(result['archive_sha256_written_stream'], hashlib.sha256((root/'PAC_old.zip').read_bytes()).hexdigest().upper())


if __name__ == '__main__':
    unittest.main()
