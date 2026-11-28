import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.extraction.chunker import SmartChunker
from src.resolution.coarse_clustering import CoarseClusterer
from src.pipeline.conversation import ConversationManager


class P1RegressionTests(unittest.TestCase):
    def test_oversized_segment_is_split_under_target(self):
        text = "砂岩。" * 1000
        chunks = SmartChunker(target_tokens=100, min_tokens=10).chunk(text, source_doc="x")
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunk.token_count <= 100 for chunk in chunks))

    @patch("src.resolution.coarse_clustering.load_embedding_model")
    def test_coarse_clustering_blocks_chain_merge(self, load_model):
        model = SimpleNamespace(encode=lambda texts, normalize_embeddings=True: np.array([[1., 0.], [.8, .6], [0., 1.]]))
        load_model.return_value = model
        clusterer = CoarseClusterer(model_name="local", threshold=0.7)
        entities = [{"name": "A"}, {"name": "B"}, {"name": "C"}]
        clusters = clusterer.cluster(entities)
        self.assertEqual([[e["name"] for e in cluster] for cluster in clusters], [["A", "B"], ["C"]])

    def test_conversation_context_is_kept_with_entities(self):
        conv = ConversationManager()
        conv.add_turn("砂岩是什么？", "砂岩是沉积岩。[c1]", ["砂岩"])
        self.assertEqual(conv.resolve_pronouns("它有什么作用？"), "砂岩有什么作用？")
        self.assertIn("砂岩是沉积岩", conv.recent_context)


if __name__ == "__main__":
    unittest.main()
