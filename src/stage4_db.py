"""Этап 4. Интеграция в БД (SQLite) + эмбеддинги для семантического поиска.

Схема:
  topics(id, name, description)
  faq_items(id, topic_id, question, answer, source_call_id, confidence_score, support, embedding)
  meta(key, value) — словарь TF-IDF векторизатора для повторного использования при поиске.

Эмбеддинг = L2-нормированный TF-IDF вектор вопроса (char 3-5 + word 1-2),
сериализованный float32-массив. Семантический поиск — косинусная близость.
Схема переносима на PostgreSQL + pgvector (см. README).
"""
from __future__ import annotations

import json
import sqlite3

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import DB_PATH, FAQ_JSON

SCHEMA = """
CREATE TABLE IF NOT EXISTS topics (
    id INTEGER PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    description TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS faq_items (
    id INTEGER PRIMARY KEY,
    topic_id INTEGER NOT NULL REFERENCES topics(id),
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    source_call_id TEXT,
    confidence_score REAL,
    support INTEGER DEFAULT 1,
    embedding BLOB
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);
"""

TOPIC_DESCRIPTIONS = {
    "Договор и оплата": "Заключение договоров, стоимость, оплата, рассрочка, возврат средств",
    "Подача документов и Госуслуги": "Подача заявлений через Госуслуги, оригиналы, согласие, комплект документов",
    "Конкурс, списки и зачисление": "Конкурсные списки, рейтинг, приказы о зачислении, проходные баллы",
    "Бюджет и баллы": "Бюджетные места, баллы ЕГЭ, минимальные пороги",
    "Вступительные экзамены": "Внутренние вступительные испытания: формат, даты, содержание",
    "Общежитие": "Предоставление общежития, очередь, условия проживания",
    "Направления и программы": "Специальности и направления подготовки, колледж, бакалавриат, магистратура",
    "Льготы и целевой прием": "Льготы, квоты, целевые договоры, олимпиадники",
    "Перевод и отчисление": "Переводы между программами, академический отпуск, отчисление",
    "Иностранные абитуриенты": "Прием иностранных граждан, визы, документы",
    "Подготовительные курсы": "Курсы подготовки к вступительным испытаниям",
    "Расписание и учебный процесс": "Расписание занятий, стипендия, учебный процесс",
    "Прочее": "Вопросы вне основной таксономии",
}


def _vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1)


def build_db(faq: pd.DataFrame, db_path=DB_PATH) -> sqlite3.Connection:
    """Создает БД с нуля и наполняет FAQ + эмбеддингами."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(SCHEMA)
    cur.execute("DELETE FROM faq_items")
    cur.execute("DELETE FROM topics")
    cur.execute("DELETE FROM meta")

    topic_ids = {}
    for name, desc in TOPIC_DESCRIPTIONS.items():
        cur.execute("INSERT OR IGNORE INTO topics(name, description) VALUES (?, ?)", (name, desc))
        topic_ids[name] = cur.execute("SELECT id FROM topics WHERE name=?", (name,)).fetchone()[0]

    vec = _vectorizer()
    X = vec.fit_transform(faq["question"]).astype(np.float32)

    for i, row in enumerate(faq.itertuples()):
        emb = sparse.csr_matrix(X[i]).toarray().astype(np.float32).tobytes()
        cur.execute(
            """INSERT INTO faq_items(topic_id, question, answer, source_call_id,
                                     confidence_score, support, embedding)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                topic_ids[row.topic], row.question, row.answer,
                row.source_call_id, row.confidence_score, row.support, emb,
            ),
        )
    cur.execute(
        "INSERT INTO meta(key, value) VALUES ('tfidf_vocab', ?)",
        (json.dumps(vec.vocabulary_, ensure_ascii=False),),
    )
    conn.commit()
    return conn


def search(conn: sqlite3.Connection, query: str, top_k: int = 3) -> list[dict]:
    """Семантический поиск по FAQ: косинусная близость TF-IDF векторов."""
    # Векторизатор переобучается на корпусе вопросов из БД (idf восстанавливается)
    questions = pd.read_sql("SELECT id, question FROM faq_items", conn)
    vec = _vectorizer()
    vec.fit(questions["question"])
    qv = vec.transform([query]).toarray().astype(np.float32)[0]
    scores = []
    for item_id, blob in conn.execute("SELECT id, embedding FROM faq_items"):
        emb = np.frombuffer(blob, dtype=np.float32)
        num = float(np.dot(qv, emb))
        den = float(np.linalg.norm(qv) * np.linalg.norm(emb) + 1e-9)
        scores.append((item_id, num / den))
    scores.sort(key=lambda x: -x[1])
    top_ids = [i for i, s in scores[:top_k] if s > 0.05]
    if not top_ids:
        return []
    rows = pd.read_sql(
        f"""SELECT f.id, t.name AS topic, f.question, f.answer, f.confidence_score
            FROM faq_items f JOIN topics t ON t.id = f.topic_id
            WHERE f.id IN ({','.join(map(str, top_ids))})""",
        conn,
    )
    score_map = dict(scores)
    rows["similarity"] = rows["id"].map(score_map).round(3)
    return rows.sort_values("similarity", ascending=False).to_dict("records")


def export_json(faq: pd.DataFrame, path=FAQ_JSON) -> None:
    """Выгрузка FAQ в JSON (для чат-бота / базы знаний)."""
    faq.to_json(path, orient="records", force_ascii=False, indent=2)


if __name__ == "__main__":
    import sys

    q = sys.argv[1] if len(sys.argv) > 1 else "как оплатить общежитие"
    conn = sqlite3.connect(DB_PATH)
    for hit in search(conn, q):
        print(f"[{hit['similarity']}] {hit['topic']}: {hit['question']}")
