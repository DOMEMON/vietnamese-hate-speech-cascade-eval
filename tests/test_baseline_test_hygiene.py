import io
import unittest
from unittest.mock import MagicMock, patch

from tools.prepare_native_baselines import input_key, protected_keys


class TextOnlyRow:
    def __getitem__(self, key):
        if key != "review":
            raise AssertionError("Protected label/annotation access")
        return "raw sentence"


class Tokenizer:
    def __init__(self):
        self.calls = []

    def encode(self, text, **kwargs):
        self.calls.append((text, kwargs))
        return [0, 5, 2]


class ProtectedTestHygiene(unittest.TestCase):
    def test_guard_reads_only_review_and_returns_no_labels_or_text(self):
        path = MagicMock()
        path.open.return_value = io.StringIO("unused")
        reader = MagicMock()
        reader.fieldnames = ["review", "category", "toxic_spans"]
        reader.__iter__.return_value = iter([TextOnlyRow()])
        tokenizers = {arm: Tokenizer() for arm in ("phobert_linear", "visobert_linear")}
        with patch("tools.prepare_native_baselines.csv.DictReader", return_value=reader):
            keys, count = protected_keys(path, tokenizers, lambda text: "segmented " + text)
        self.assertEqual(count, 1)
        self.assertEqual(keys, {arm: {input_key([0, 5, 2])} for arm in tokenizers})
        self.assertEqual(tokenizers["phobert_linear"].calls[0][0], "segmented raw sentence")
        self.assertEqual(tokenizers["visobert_linear"].calls[0][0], "raw sentence")
        self.assertEqual(tokenizers["visobert_linear"].calls[0][1],
                         {"max_length": 256, "truncation": True, "add_special_tokens": True})


if __name__ == "__main__":
    unittest.main()
