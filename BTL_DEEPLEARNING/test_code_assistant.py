import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from code_assistant import (
    AssistantError,
    build_parser,
    chunk_text,
    cosine_similarity,
    fit_context,
    is_indexable,
    load_llm,
    main,
    qa_jsonl_chunks,
    select_device,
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
        self.assertTrue(is_indexable(Path("knowledge/qa.jsonl")))


class QAKnowledgeTests(unittest.TestCase):
    def test_jsonl_qa_keeps_source_line_and_formats_answer(self):
        chunks = qa_jsonl_chunks(
            "knowledge/qa.jsonl",
            '\n{"question":"Cách tạo index?","answer":"Chạy lệnh index.","source":"README.md"}\n',
        )
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["line_start"], 2)
        self.assertIn("Question: Cách tạo index?", chunks[0]["content"])
        self.assertIn("Answer: Chạy lệnh index.", chunks[0]["content"])
        self.assertIn("Source: README.md", chunks[0]["content"])

    def test_jsonl_qa_rejects_missing_answer(self):
        with self.assertRaisesRegex(AssistantError, "non-empty answer"):
            qa_jsonl_chunks("knowledge/qa.jsonl", '{"question":"Cách tạo index?"}')

    def test_jsonl_qa_reports_malformed_json_with_line(self):
        with self.assertRaisesRegex(AssistantError, r"qa\.jsonl:1"):
            qa_jsonl_chunks("knowledge/qa.jsonl", "{not json}")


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


class DeviceSelectionTests(unittest.TestCase):
    def test_selects_cuda_when_available(self):
        self.assertEqual(select_device(True), "cuda:0")

    def test_falls_back_to_cpu_unless_gpu_is_required(self):
        self.assertEqual(select_device(False), "cpu")
        with self.assertRaisesRegex(AssistantError, "CUDA is required"):
            select_device(False, require_gpu=True)

    def test_require_gpu_flag_is_available_before_command(self):
        args = build_parser().parse_args(["--require-gpu", "generate", "question"])
        self.assertTrue(args.require_gpu)

    def test_require_gpu_stops_before_indexing_when_cuda_is_unavailable(self):
        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: False)

        with patch.dict(sys.modules, {"torch": torch}):
            with patch("code_assistant.index_path") as index_path:
                self.assertEqual(main(["--require-gpu", "index", "."]), 1)

        index_path.assert_not_called()


class GpuPlacementTests(unittest.TestCase):
    def test_language_model_is_placed_on_the_current_cuda_device(self):
        class FakeDevice:
            type = "cuda"

            def __str__(self):
                return "cuda:1"

        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 1,
            get_device_name=lambda _index: "Test GPU",
        )
        torch.float16 = "float16"
        torch.float32 = "float32"

        model = types.SimpleNamespace(
            device=FakeDevice(),
            eval=lambda: model,
        )
        tokenizer = object()
        model_loader = types.SimpleNamespace(
            from_pretrained=lambda _model_id, **kwargs: (captured.update(kwargs) or model)
        )
        tokenizer_loader = types.SimpleNamespace(
            from_pretrained=lambda _model_id: tokenizer
        )
        transformers = types.ModuleType("transformers")
        transformers.AutoModelForCausalLM = model_loader
        transformers.AutoTokenizer = tokenizer_loader
        transformers.BitsAndBytesConfig = object
        captured = {}

        load_llm.cache_clear()
        with patch.dict(
            sys.modules, {"torch": torch, "transformers": transformers}
        ):
            loaded_tokenizer, loaded_model = load_llm("test-model", False)
        load_llm.cache_clear()

        self.assertIs(loaded_tokenizer, tokenizer)
        self.assertIs(loaded_model, model)
        self.assertEqual(captured["device_map"], {"": 1})
        self.assertEqual(captured["torch_dtype"], "float16")


if __name__ == "__main__":
    unittest.main()
