<div align="center">
  <img src="docs/images/hero.svg" alt="Alzheimer Research RAG" width="100%">

  # Alzheimer Research RAG

  **Локальный научный ассистент для поиска по публикациям о болезни Альцгеймера**

  [![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
  [![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
  [![FAISS](https://img.shields.io/badge/Search-FAISS-0099CC)](https://github.com/facebookresearch/faiss)
  [![Ollama](https://img.shields.io/badge/LLM-Ollama-111111)](https://ollama.com/)
  [![Local first](https://img.shields.io/badge/Privacy-Local_first-4F46E5)](#как-это-работает)
</div>

Alzheimer Research RAG — исследовательский прототип Retrieval-Augmented Generation для работы с научной литературой о болезни Альцгеймера. Система извлекает релевантные фрагменты из локального FAISS-индекса, передаёт их локальной LLM через Ollama и показывает источники с PMID, годом и журналом.

> [!WARNING]
> Проект не является медицинским изделием и не предназначен для диагностики, выбора терапии или принятия клинических решений. Ответы модели могут быть неполными или ошибочными — проверяйте каждое утверждение по первоисточникам.

## Возможности

- семантический поиск по заголовкам, аннотациям и метаданным статей;
- локальный векторный индекс FAISS;
- embeddings `all-MiniLM-L6-v2`;
- генерация grounded-ответов локальной моделью `llama3.2` через Ollama;
- русский и английский язык запросов;
- отображение найденных фрагментов, PMID, года и журнала;
- настройка числа фрагментов контекста в Streamlit;
- отсутствие обязательного облачного API для инференса.

Локальный рабочий корпус проекта содержит 100 публикаций PubMed и разбивается примерно на 800 фрагментов. Данные и готовый индекс намеренно не публикуются в Git.

## Как это работает

```mermaid
flowchart LR
    Q[Исследовательский вопрос] --> E[Sentence Transformer]
    E --> F[(FAISS index)]
    F --> K[Top-k фрагментов]
    K --> P[Контекстный prompt]
    P --> L[Ollama · llama3.2]
    L --> A[Ответ]
    K --> S[PMID и метаданные]
    S --> A
```

1. Запрос кодируется той же embedding-моделью, которая использовалась при индексации.
2. FAISS выполняет поиск ближайших фрагментов по L2-расстоянию.
3. Найденные тексты добавляются в prompt с требованием отвечать только по контексту.
4. Локальная LLM формирует ответ, а интерфейс отдельно показывает извлечённые источники.

Подробнее: [архитектура системы](docs/architecture.md).

## Быстрый старт

### 1. Установите Python-зависимости

```bash
git clone <repository-url>
cd alzheimer-research-rag
python -m venv .venv
```

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Подготовьте локальную LLM

Установите [Ollama](https://ollama.com/) и загрузите модель:

```bash
ollama pull llama3.2
```

### 3. Добавьте корпус

Поместите CSV с научными статьями в `data/corpus/`. Минимально необходимы столбцы `title` и `abstract`; для корректных ссылок также рекомендуются `pmid`, `year`, `journal` и `doi`.

```text
data/corpus/alzheimer_articles.csv
```

### 4. Постройте индекс

```bash
python scripts/build_index.py --input data/corpus/alzheimer_articles.csv
```

Скрипт создаст:

```text
data/index/alzheimer_index.faiss
data/index/metadata.json
```

### 5. Запустите интерфейс

```bash
streamlit run app.py
```

## Структура репозитория

```text
alzheimer-research-rag/
├── .github/
│   ├── ISSUE_TEMPLATE/      # шаблоны ошибок и улучшений
│   └── workflows/           # CI-проверка Python
├── data/
│   ├── corpus/              # локальные CSV/JSON, не коммитятся
│   ├── index/               # FAISS и metadata.json, не коммитятся
│   └── README.md            # схема данных и правила хранения
├── docs/
│   ├── architecture.md      # устройство RAG-конвейера
│   └── images/              # графика README
├── notebooks/
│   └── README.md            # правила для воспроизводимых экспериментов
├── scripts/
│   └── build_index.py       # построение индекса из CSV
├── src/
│   └── alzheimer_rag/
│       ├── __init__.py
│       └── core.py          # retrieval и генерация ответа
├── app.py                   # Streamlit-приложение
├── CONTRIBUTING.md
├── requirements.txt
└── README.md
```

## Формат корпуса

| Поле | Обязательность | Назначение |
|---|---:|---|
| `title` | да | заголовок публикации |
| `abstract` | да | основной текст для retrieval |
| `pmid` | рекомендуется | идентификатор PubMed |
| `pmcid` | нет | идентификатор PubMed Central |
| `year` | нет | год публикации |
| `journal` | нет | журнал |
| `doi` | нет | постоянная ссылка на публикацию |
| `authors`, `keywords` | нет | дополнительный контекст |

Полный контракт данных описан в [data/README.md](data/README.md).

## Конфигурация

| Переменная | Значение по умолчанию | Назначение |
|---|---|---|
| `ALZHEIMER_RAG_EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | модель embeddings для запроса |
| `ALZHEIMER_RAG_LLM_MODEL` | `llama3.2` | локальная модель Ollama |

Модель embeddings при поиске должна совпадать с моделью, которой построен FAISS-индекс.

## Ограничения

- небольшой корпус не покрывает всю литературу по болезни Альцгеймера;
- L2-близость показывает семантическое соседство, но не качество доказательств;
- система не оценивает дизайн исследования, риск систематической ошибки и уровень доказательности;
- перечень найденных фрагментов не гарантирует, что LLM действительно использовала каждый из них;
- локальная модель может некорректно связать утверждение с номером источника;
- обновление корпуса и индекса пока выполняется вручную.

## Roadmap

- [ ] автоматизированное обновление корпуса через PubMed API;
- [ ] ссылки на PubMed/PMC и DOI прямо в интерфейсе;
- [ ] hybrid retrieval: dense embeddings + BM25;
- [ ] reranking найденных фрагментов;
- [ ] оценка retrieval-метрик на наборе контрольных вопросов;
- [ ] проверка цитат и защита от неподтверждённых медицинских утверждений;
- [ ] Docker Compose для приложения и Ollama.

Идеи и исправления приветствуются — см. [CONTRIBUTING.md](CONTRIBUTING.md).
