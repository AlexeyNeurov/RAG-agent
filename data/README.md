# Данные Alzheimer Research RAG

Содержимое `data/corpus/` и `data/index/` является локальным и исключено из Git.

## Каталоги

```text
data/
├── corpus/   # исходные CSV/JSON с публикациями
└── index/    # FAISS-индекс и metadata.json
```

## Минимальная схема CSV

```csv
pmid,title,abstract,year,journal,doi
12345678,Example title,Example abstract,2025,Example Journal,10.0000/example
```

Обязательные значения для содержательного поиска — `title` и `abstract`. Пустые метаданные допустимы, но ухудшают проверяемость ответа.

## Метаданные индекса

`scripts/build_index.py` создаёт `metadata.json`, где каждой позиции соответствует вектор с тем же номером в FAISS:

```json
{
  "text": "Фрагмент статьи...",
  "pmid": "12345678",
  "pmcid": "PMC1234567",
  "title": "Example title",
  "year": "2025",
  "journal": "Example Journal",
  "doi": "10.0000/example",
  "chunk_id": "12345678_0"
}
```

## Воспроизводимость и лицензии

Перед публикацией корпуса проверьте условия PubMed/PMC и каждого полнотекстового источника. Храните дату запроса, поисковую строку, версию embedding-модели и параметры чанкинга. Не загружайте индекс из неизвестного источника и не используйте старый `metadata.pkl`: проект перешёл на проверяемый JSON-формат.

