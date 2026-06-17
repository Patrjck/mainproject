import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from pathlib import Path


def load_sentences(input_path: str) -> list[str]:
    """Загружает предложения из файла."""
    with open(input_path, "r", encoding="utf-8") as f:
        sentences = [line.strip() for line in f if line.strip()]
    return sentences


def rank_sentences_by_importance(
    input_path: str,
    output_path: str = None,
    model_name: str = "intfloat/multilingual-e5-base",
    n_clusters: int = 3,
    batch_size: int = 32
) -> tuple[list[str], list[float], str]:
    """
    Ранжируем предложения по степени важности и возвращаем результаты.
    Возвращаем: (sentences, importance_scores, main_topic)
    """
    if output_path is None:
        output_path = str(Path(input_path).with_name("importance.txt"))

    sentences = load_sentences(input_path)
    
    if not sentences:
        raise ValueError("Файл с предложениями пуст")

    # Загрузка модели и вычисление эмбеддингов
    model = SentenceTransformer(
    r"D:/UTM/Diplom/e5-base"
    )
    
    embeddings = model.encode(
        sentences,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True
    )

    # Нормализация
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    # Кластеризация
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(embeddings)

    # Главный кластер 
    main_cluster = np.bincount(labels).argmax()
    cluster_indices = np.where(labels == main_cluster)[0]
    cluster_embeddings = embeddings[cluster_indices]

    # Взвешенный центроид главного кластера
    lengths = np.array([len(sentences[i].split()) for i in cluster_indices])
    weights = lengths / lengths.sum()
    centroid = np.average(cluster_embeddings, axis=0, weights=weights)

    # Схожесть с центроидом (близость к главной теме)
    similarities_to_centroid = cosine_similarity([centroid], embeddings)[0]

    # Центральность (средняя схожесть с другими предложениями)
    pairwise_sim = cosine_similarity(embeddings)
    centrality = pairwise_sim.mean(axis=1)

    # Позиционный вес (предпочтение началу текста)
    positions = np.arange(len(sentences))
    position_score = 1 - (positions / len(sentences))

    # Комбинированный скор важности
    importance_scores = (
        0.6 * similarities_to_centroid +
        0.3 * centrality +
        0.1 * position_score
    )

    # Главная тема документа
    main_topic_idx = np.argmax(similarities_to_centroid)
    main_topic = sentences[main_topic_idx]

    # Сортируем предложения по важности
    results = list(zip(sentences, importance_scores))
    results.sort(key=lambda x: x[1], reverse=True)

    # Сохранение результата
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"Главная тема: {main_topic}\n")
        f.write("=" * 80 + "\n\n")
        for i, (sentence, score) in enumerate(results, 1):
            f.write(f"{i:3d}. {score:.4f} | {sentence}\n")

    return sentences, importance_scores.tolist(), main_topic


#Отдельная функция только для получения ранжированных предложений
def get_ranked_sentences(input_path: str, top_n: int = None):
    """Возвращает список предложений, отсортированных по важности."""
    _, scores, _ = rank_sentences_by_importance(input_path)
    sentences = load_sentences(input_path)
    
    # Сортируем
    sorted_pairs = sorted(zip(sentences, scores), key=lambda x: x[1], reverse=True)
    
    if top_n:
        return [sent for sent, _ in sorted_pairs[:top_n]]
    return [sent for sent, _ in sorted_pairs]