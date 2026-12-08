import logging

from sentence_transformers import CrossEncoder
from torch.nn import Sigmoid

from src.config import Settings

logger = logging.getLogger(__name__)


class Reranker:
    def __init__(self, settings: Settings) -> None:
        self.model_name = settings.models.reranker
        self.batch_size = settings.embed.batch_size
        logger.info("Loading reranker model %s", self.model_name)
        self.model = CrossEncoder(
            self.model_name, activation_fn=Sigmoid(), model_kwargs={"use_kernels": False}
        )

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        scores = self.model.predict(
            [(query, text) for text in texts],
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [float(score) for score in scores]
