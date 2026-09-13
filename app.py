import streamlit as st

from src.alzheimer_rag import AlzheimerRAG

st.set_page_config(
    page_title="Alzheimer Research RAG",
    page_icon="🧠",
    layout="wide",
)

# Заголовок приложения
st.title("🧠 RAG-Ассистент для поиска терапевтических мишеней при болезни Альцгеймера")
st.markdown("""
Система использует RAG (Retrieval-Augmented Generation), чтобы искать ответы на вопросы
о потенциальных терапевтических мишенях в локальной коллекции научных статей.
""")
st.warning(
    "Исследовательский прототип: ответы могут содержать ошибки и не являются "
    "медицинской рекомендацией. Проверяйте выводы по первоисточникам."
)

# Инициализация RAG-системы (кэшируем, чтобы не загружать каждый раз)
@st.cache_resource
def load_rag_system():
    return AlzheimerRAG()

try:
    rag = load_rag_system()
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.code(
        "python scripts/build_index.py "
        "--input data/corpus/alzheimer_articles_cleaned_20260119.csv"
    )
    st.stop()

# Боковая панель с настройками
with st.sidebar:
    st.header("⚙️ Настройки поиска")
    num_chunks = st.slider("Количество релевантных фрагментов для поиска", 3, 10, 5)
    
    st.header("📚 О системе")
    st.metric("Фрагментов", f"{rag.index.ntotal:,}")
    st.metric("Научных статей", f"{rag.article_count:,}")
    st.caption("Поиск выполняется по заголовкам, аннотациям и метаданным.")

# Основная область: ввод запроса
query = st.text_input(
    "💬 **Задайте ваш исследовательский вопрос:**",
    placeholder="Например: What are potential targets for Alzheimer's disease treatment?",
    key="query_input"
)

if query:
    with st.spinner("🔍 Ищу релевантные фрагменты в статьях..."):
        # Поиск релевантных чанков
        context_chunks = rag.retrieve(query, k=num_chunks)
    
    if context_chunks:
        with st.spinner("🤖 Генерирую ответ на основе найденных источников..."):
            # Генерация ответа
            answer, sources = rag.generate_answer(query, context_chunks)
        
        # Отображение ответа
        st.subheader("📋 Ответ:")
        st.markdown(answer)
        
        # Отображение использованных источников
        st.subheader("📚 Найденные источники:")
        for i, source in enumerate(sources):
            metadata = source["source"]
            title = metadata.get("title") or "Без названия"
            with st.expander(f"**Источник {i+1}:** {title[:80]}..."):
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.write(f"**Заголовок:** {title}")
                    st.write(f"**Текст фрагмента:**")
                    st.text(source['text'][:500] + "..." if len(source['text']) > 500 else source['text'])
                with col2:
                    st.write(f"**PMID:** {metadata.get('pmid') or '—'}")
                    st.write(f"**Год:** {metadata.get('year') or '—'}")
                    st.write(f"**Журнал:** {metadata.get('journal') or '—'}")
                    st.caption(f"L2 distance: {source['distance']:.3f}")
    else:
        st.warning("По вашему запросу не найдено релевантных фрагментов. Попробуйте переформулировать вопрос.")
else:
    # Примеры вопросов при пустом вводе
    st.subheader("💡 Примеры вопросов для тестирования:")
    example_queries = [
        "What are potential targets for Alzheimer's disease treatment?",
        "Are the targets druggable with small molecules, biologics, or other modalities?",
        "What additional studies are needed to advance these targets?",
        "Какие мишени связаны с тау-белком при болезни Альцгеймера?",
        "Какие существуют стратегии снижения нейровоспаления при Альцгеймере?"
    ]
    
    for example in example_queries:
        if st.button(example, key=example):
            st.session_state.query_input = example
            st.rerun()

# Футер приложения
st.divider()
st.caption("Alzheimer Research RAG · FAISS · Sentence Transformers · Ollama")
