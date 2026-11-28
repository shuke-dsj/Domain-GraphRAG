import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.embedding import clear_embedding_model_cache, load_embedding_model
from src.resolution.coarse_clustering import CoarseClusterer
from src.storage.vector_index import VectorIndexManager


LOCAL_MODEL = Path(__file__).resolve().parents[1] / "models" / "paraphrase-multilingual-MiniLM-L12-v2"


class EmbeddingTests(unittest.TestCase):
    @patch("src.embedding.SentenceTransformer")
    def test_local_directory_forces_local_files_on_both_paths(self, constructor):
        with tempfile.TemporaryDirectory() as directory:
            manager = VectorIndexManager(SimpleNamespace(), model_name=directory)
            self.assertIs(manager.model, manager.model)
            constructor.assert_called_once_with(
                str(Path(directory).resolve()), device="cpu", local_files_only=True
            )
            constructor.reset_mock()
            clear_embedding_model_cache()
            CoarseClusterer(model_name=directory)
            constructor.assert_called_once_with(
                str(Path(directory).resolve()), device="cpu", local_files_only=True
            )

    @patch("src.embedding.SentenceTransformer")
    def test_hub_id_respects_offline_setting(self, constructor):
        model_id = "example-org/example-model"
        for offline_mode in (False, True):
            with self.subTest(offline_mode=offline_mode):
                load_embedding_model(model_id, "cpu", offline_mode=offline_mode)
                constructor.assert_called_with(
                    model_id, device="cpu", local_files_only=offline_mode
                )

    @unittest.skipUnless(
        (LOCAL_MODEL / "model.safetensors").is_file(), "需要项目内的本地 embedding 权重"
    )
    def test_local_weights_load_and_encode_without_network(self):
        # 记录调用次数，以捕获第三方库内部吞掉的网络异常。
        network = Mock(side_effect=AssertionError("本地模型尝试访问网络"))
        manager = VectorIndexManager(SimpleNamespace(), model_name=str(LOCAL_MODEL))
        with (
            patch("httpx.Client.send", network),
            patch("requests.Session.send", network),
            patch("socket.getaddrinfo", network),
            patch("socket.socket.connect", network),
        ):
            self.assertEqual(manager.dim, 384)
            vectors = manager.model.encode(
                ["砂岩可以作为储层岩石"], normalize_embeddings=True
            )
        network.assert_not_called()
        self.assertEqual(vectors.shape, (1, 384))
        self.assertTrue(np.isfinite(vectors).all())
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1.0], atol=1e-5)
