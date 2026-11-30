"""Этап 2. Интенциональный анализ и кластеризация.

- Правиловый классификатор тем по таксономии из config (multi-label).
  При подключении LLM этот шаг заменяется промптом INTENT_PROMPT (prompts.py) —
  правиловая разметка служит детерминированным fallback'ом.
- TF-IDF + KMeans по «прочим» диалогам, чтобы найти темы, не покрытые таксономией.
- Расчет метрик тем: частота, доля эскалаций, средняя длина ответа оператора.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import ESCALATION_MARKERS, TOPICS
from . import llm_client
from .prompts import INTENT_PROMPT


def applicant_text(turns) -> str:
    return " ".join(t.text for t in turns if t.role == "Абитуриент").lower()


def operator_text(turns) -> str:
    return " ".join(t.text for t in turns if t.role == "Сотрудник").lower()


def classify_topics(text: str) -> list[str]:
    """Возвращает список тем, упомянутых в тексте абитуриента."""
    return [topic for topic, roots in TOPICS.items() if any(r in text for r in roots)]


def classify_topics_llm(applicant_turns: str) -> list[str] | None:
    """LLM-вариант интент-анализа (Этап 2): извлекает интенты и их темы
    через INTENT_PROMPT. Возвращает None, если LLM не настроена — тогда
    вызывающий код использует правиловый classify_topics."""
    result = llm_client.chat_json(
        INTENT_PROMPT.format(topics=", ".join(TOPICS), applicant_turns=applicant_turns)
    )
    if not isinstance(result, list):
        return None
    topics = [r["topic"] for r in result if isinstance(r, dict) and r.get("topic") in TOPICS]
    return topics or None


def has_escalation(op_text: str) -> bool:
    return any(m in op_text for m in ESCALATION_MARKERS)


def annotate(df: pd.DataFrame) -> pd.DataFrame:
    """Размечает диалоги темами и метриками."""
    df = df.copy()
    df["appl_text"] = df["turns"].map(applicant_text)
    df["op_text"] = df["turns"].map(operator_text)
    df["topics"] = df["appl_text"].map(classify_topics)
    df["escalated"] = df["op_text"].map(has_escalation)
    df["op_len"] = df["op_text"].str.len()
    return df


def topic_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Статистика по темам: частота, эскалации, длина ответа оператора."""
    rows = []
    exploded = df.explode("topics").dropna(subset=["topics"])
    for topic, g in exploded.groupby("topics"):
        rows.append(
            dict(
                topic=topic,
                calls=len(g),
                share=len(g) / len(df),
                escalation_rate=g["escalated"].mean(),
                avg_operator_len=g["op_len"].mean(),
            )
        )
    stats = pd.DataFrame(rows).sort_values("calls", ascending=False)
    # Индекс «сложности»: темы с частыми эскалациями и длинными ответами
    stats["pain_score"] = (
        stats["escalation_rate"] * 0.6
        + (stats["avg_operator_len"] / stats["avg_operator_len"].max()) * 0.4
    )
    return stats.reset_index(drop=True)


def cluster_unclassified(df: pd.DataFrame, n_clusters: int = 8) -> pd.DataFrame:
    """Кластеризует диалоги без темы (TF-IDF + KMeans) и возвращает топ-слова кластеров."""
    rest = df[df["topics"].map(len) == 0]
    if len(rest) < n_clusters * 3:
        return pd.DataFrame(columns=["cluster", "size", "top_terms"])
    vec = TfidfVectorizer(max_features=5000, min_df=3, ngram_range=(1, 2))
    X = vec.fit_transform(rest["appl_text"])
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    labels = km.fit_predict(X)
    terms = np.array(vec.get_feature_names_out())
    rows = []
    for c in range(n_clusters):
        center = km.cluster_centers_[c]
        top = terms[center.argsort()[-8:][::-1]]
        rows.append(dict(cluster=c, size=int((labels == c).sum()), top_terms=", ".join(top)))
    return pd.DataFrame(rows).sort_values("size", ascending=False)


if __name__ == "__main__":
    from .stage1_data import load_calls

    df = annotate(load_calls())
    print(topic_stats(df).to_string(index=False))
    print("\nКластеры неклассифицированных:")
    print(cluster_unclassified(df).to_string(index=False))
