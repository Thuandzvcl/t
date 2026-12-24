import unittest
from pathlib import Path

from code_assistant import (
    AssistantError,
    chunk_text,
    cosine_similarity,
    fit_context,
    is_indexable,
)


class ChunkTextTests(unittest.TestCase):
    def test_chunks_overlap_and_keep_line_numbers(self):
        chunks = chunk_text(
            "module.py", "\n".join(f"line {number}" for number in range(1, 7)),
            max_lines=3, overlap=1, max_chars=100,
        )
        self.assertEqual(
            [(item["line_start"], item["line_end"]) for item in chunks],
            [(1, 3), (3, 5), (5, 6)],
        )

    def test_splits_a_single_oversized_line_without_dropping_text(self):
        chunks = chunk_text("large.py", "abcdefghij", max_chars=4)
        self.assertEqual([item["content"] for item in chunks], ["abcd", "efgh", "ij"])


class IndexFilteringTests(unittest.TestCase):
    def test_excludes_environment_and_key_files(self):
        self.assertFalse(is_indexable(Path(".env")))
        self.assertFalse(is_indexable(Path("private.pem")))

    def test_includes_supported_source_and_docs(self):
        self.assertTrue(is_indexable(Path("src/main.py")))
        self.assertTrue(is_indexable(Path("README.md")))


class SimilarityTests(unittest.TestCase):
    def test_cosine_similarity(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [1.0, 1.0]), 0.7071, 4)

    def test_rejects_mismatched_embedding_dimensions(self):
        with self.assertRaises(AssistantError):
            cosine_similarity([1.0], [1.0, 0.0])


class FitContextTests(unittest.TestCase):
    def test_drops_lowest_ranked_chunks_until_it_fits(self):
        self.assertEqual(fit_context([1, 2, 3], lambda c: 10 * len(c), 20), [1, 2])

    def test_rejects_prompt_that_cannot_fit(self):
        with self.assertRaises(AssistantError):
            fit_context([], lambda c: 99, 20)


if __name__ == "__main__":
    unittest.main()
