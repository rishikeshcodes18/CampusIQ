import logging

from sentence_transformers import SentenceTransformer

from src.config import Settings

logger = logging.getLogger(__name__)


class Embedder:
    def __init__(self, settings: Settings) -> None:
        self.model_name = settings.models.embedding
        self.batch_size = settings.embed.batch_size
        logger.info("Loading embedding model %s", self.model_name)
        self.model = SentenceTransformer(self.model_name, model_kwargs={"use_kernels": False})

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.tolist()
