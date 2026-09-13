import json
import os
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_community.llms import Ollama


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INDEX_PATH = PROJECT_ROOT / "data" / "index" / "alzheimer_index.faiss"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "data" / "index" / "metadata.json"


class AlzheimerRAG:
    """Локальный retrieval-augmented generation pipeline для научных статей."""

    def __init__(
        self,
        index_path=DEFAULT_INDEX_PATH,
        metadata_path=DEFAULT_METADATA_PATH,
        model_name=None,
        llm_model=None,
    ):
        index_path = Path(index_path)
        metadata_path = Path(metadata_path)

        if not index_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                "Индекс не найден. Создайте его командой "
                "`python scripts/build_index.py --input <corpus.csv>`."
            )

        self.index = faiss.read_index(str(index_path))
        with metadata_path.open("r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        if len(self.metadata) != self.index.ntotal:
            raise ValueError(
                "Число записей metadata не совпадает с числом векторов FAISS. "
                "Пересоберите индекс скриптом scripts/build_index.py."
            )
        if self.metadata and "text" not in self.metadata[0]:
            raise ValueError(
                "В metadata отсутствует текст чанков. Пересоберите индекс "
                "скриптом scripts/build_index.py."
            )

        model_name = model_name or os.getenv(
            "ALZHEIMER_RAG_EMBEDDING_MODEL", "all-MiniLM-L6-v2"
        )
        llm_model = llm_model or os.getenv("ALZHEIMER_RAG_LLM_MODEL", "llama3.2")

        self.embedder = SentenceTransformer(model_name)
        self.llm = Ollama(model=llm_model, temperature=0.3)

    @property
    def article_count(self):
        """Количество уникальных статей в индексе."""
        return len({item.get("pmid") for item in self.metadata if item.get("pmid")})

    def retrieve(self, query, k=5):
        """Возвращает ближайшие к запросу фрагменты и их метаданные."""
        k = min(max(int(k), 1), self.index.ntotal)
        query_embedding = self.embedder.encode([query]).astype("float32")
        distances, indices = self.index.search(query_embedding.astype('float32'), k)

        results = []
        for distance, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue
            item = self.metadata[idx]
            results.append({
                "text": item.get("text", ""),
                "distance": float(distance),
                "source": {
                    "pmid": item.get("pmid"),
                    "title": item.get("title"),
                    "year": item.get("year"),
                    "journal": item.get("journal"),
                    "doi": item.get("doi"),
                },
            })
        return results

    def generate_answer(self, query, context_chunks):
        """Формирует grounded-ответ через локальную модель Ollama."""
        context_text = "\n---\n".join(
            f"[Источник {i + 1}]: {chunk['text']}"
            for i, chunk in enumerate(context_chunks)
        )

        prompt = f"""Ты — ассистент-исследователь по болезни Альцгеймера. Отвечай ТОЛЬКО на основе предоставленного контекста.
Если информации в контексте недостаточно, честно скажи об этом.

КОНТЕКСТ:
{context_text}

ВОПРОС: {query}

СФОРМИРУЙ ОТВЕТ, используя информацию из контекста. В конце укажи номера использованных источников в формате [1], [2] и т.д.
ОТВЕТ (на русском языке):"""

        answer = self.llm.invoke(prompt)
        return answer, context_chunks
