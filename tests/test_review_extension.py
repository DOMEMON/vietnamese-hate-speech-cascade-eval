import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src import full_data_benchmark as p16
from src import review_extension as ext
from tools.audit_common import ROOT


class ReviewTests(unittest.TestCase):
    def test_matched_plan(self):
        c = ext.master_config()
        self.assertFalse(c["test_evaluation_allowed"])
        self.assertEqual(len(set(ext.PLAN)), 11)
        old = {(arm, seed) for arm in p16.ARMS for seed in p16.master_config()["seeds"]}
        self.assertFalse(old.intersection(ext.PLAN))
        self.assertEqual(old.union(ext.PLAN), {(arm,s) for arm in c["arms"] for s in c["seeds"]})
        for a,s in old:
            with self.assertRaises(ValueError):
                ext.run_folder(c,a,s)
        with self.assertRaises(ValueError):
            ext.run_folder(c, ext.VISO, 42, False, "repeat")

    def test_recipe(self):
        for a in ext.ARMS:
            b = ext.resolved(ext.master_config(), a)
            old = p16.resolved(p16.master_config(), a if a != ext.VISO else "phobert_linear")
            diff = {k for k in set(b)|set(old) if b.get(k) != old.get(k)}
            allowed = {"experiment_id","protocol_id","seeds","data_dir","output_dir","smoke_output_dir",
                       "checkpoint_every_updates","min_free_gpu_gib"}
            if a == ext.VISO:
                allowed.update(("model_revision","model_name","baseline_arm","text_field"))
                self.assertEqual(b["text_field"], "text")
            self.assertFalse(diff-allowed)
            self.assertEqual(b["batch_size"]*b["grad_accum"],16)
            self.assertFalse(b["test_evaluation_allowed"])

    def test_locked_update_math(self):
        def section(name, start, end):
            return (ROOT/"src"/name).read_text(encoding="utf-8").split(start,1)[1].split(end,1)[0]
        for start,end in (("encoder_parameters =", "identity ="), ("model.train()", "pause =")):
            self.assertEqual(section("train_full_data_benchmark.py", start, end),
                             section("train_review_extension.py", start, end))

    def test_cleanup_keeps_selected_and_unrelated(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for f in ("selected_epoch1.pt","selected_epoch2.pt","last_checkpoint.pt","result.json","other.pt"):
                (folder/f).touch()
            ext.reclaim(folder,2)
            self.assertEqual({p.name for p in folder.iterdir()}, {"selected_epoch2.pt","other.pt","result.json"})
