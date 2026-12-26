import unittest
from unittest.mock import patch

from core import extractor


EMPTY = '{"action_items": [], "key_decisions": [], "open_questions": []}'


class ExtractionTests(unittest.TestCase):
    def test_empty_success_is_not_failure(self):
        with patch.object(extractor, "_invoke", return_value=EMPTY) as invoke:
            result = extractor.extract_all("[00:00:01.000] Welcome to the lecture.")
        self.assertFalse(result.warnings)
        self.assertFalse(result.action_items)
        self.assertEqual(invoke.call_count, 1)

    def test_invalid_output_is_visible_after_one_retry(self):
        with patch.object(extractor, "_invoke", return_value="") as invoke:
            result = extractor.extract_all("Alice will send the report.")
        self.assertEqual(invoke.call_count, 2)
        self.assertIn("invalid extraction response", result.warnings[0])

    def test_missing_categories_not_silently_accepted(self):
        with patch.object(extractor, "_invoke", return_value='{"action_items": []}'):
            result = extractor.extract_all("A recording.")
        self.assertTrue(result.warnings)

    def test_network_failure_is_visible_without_extra_retry(self):
        with patch.object(extractor, "_invoke", side_effect=RuntimeError("rate limit")) as invoke:
            result = extractor.extract_all("A recording.")
        self.assertEqual(invoke.call_count, 1)
        self.assertIn("request failed", result.warnings[0])

    def test_late_content_is_processed_and_timestamps_preserved(self):
        transcript = "[00:00:01.000] Introductory discussion.\n" * 35
        transcript += "[00:29:00.000] Alice will send the report tomorrow."

        def respond(prompt, text):
            if "Alice will send" in text:
                return '''{"action_items": [{"task": "Send the report", "owner": "Alice",
                    "source_timestamp": "00:29:00.000"}],
                    "key_decisions": [], "open_questions": []}'''
            return EMPTY

        with patch.object(extractor, "EXTRACTOR_CHAR_CAP", 500), patch.object(
            extractor, "_invoke", side_effect=respond
        ) as invoke:
            result = extractor.extract_all(transcript)
        self.assertGreater(invoke.call_count, 1)
        self.assertEqual(len(result.action_items), 1)
        self.assertEqual(result.action_items[0].source_timestamp, "00:29:00.000")
        self.assertFalse(result.warnings)

    def test_array_parser_preserves_all_items(self):
        self.assertEqual(extractor._extract_json('[{"task":"a"},{"task":"b"}]'),
                         [{"task": "a"}, {"task": "b"}])


if __name__ == "__main__":
    unittest.main()
