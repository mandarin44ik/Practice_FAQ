"""Точка входа: полный прогон пайплайна FAQ.

    python run_pipeline.py            # весь пайплайн
    python run_pipeline.py --search "как оплатить общежитие"   # проверка поиска
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from src.config import DB_PATH, FAQ_JSON, OUTPUT_DIR, REPORT_DIR
from src.stage1_data import load_calls
from src.stage2_intents import annotate, cluster_unclassified, topic_stats
from src.stage3_faq import deduplicate_and_pick, extract_qa_pairs
from src.stage4_db import build_db, export_json, search

plt.rcParams["font.family"] = "DejaVu Sans"


def make_charts(stats: pd.DataFrame, report_dir: Path) -> None:
    img = report_dir / "img"
    img.mkdir(parents=True, exist_ok=True)

    top10 = stats.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(top10["topic"], top10["calls"], color="#4472C4")
    ax.set_title("Топ-10 самых частых тем звонков")
    ax.set_xlabel("Число диалогов, где тема упоминается")
    for i, v in enumerate(top10["calls"]):
        ax.text(v + 10, i, str(v), va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(img / "top10_topics.png", dpi=140)
    plt.close(fig)

    pains = stats.nlargest(5, "pain_score").iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh(pains["topic"], pains["pain_score"], color="#C0504D")
    ax.set_title("Топ-5 самых сложных проблем (частые эскалации + длинные ответы)")
    ax.set_xlabel("Индекс сложности (0-1)")
    fig.tight_layout()
    fig.savefig(img / "top5_pain.png", dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--search", type=str, help="проверить семантический поиск по БД")
    parser.add_argument("--llm", action="store_true",
                        help="подключить LLM (нужен LLM_API_KEY) для канонической формулировки топ-пар FAQ")
    args = parser.parse_args()

    if args.search:
        import sqlite3

        conn = sqlite3.connect(DB_PATH)
        for hit in search(conn, args.search):
            print(f"\n[{hit['similarity']}] ({hit['topic']})\nВ: {hit['question']}\nО: {hit['answer'][:300]}")
        return

    OUTPUT_DIR.mkdir(exist_ok=True)
    print("Этап 1: загрузка и очистка...")
    df = load_calls()
    print(f"  диалогов после очистки: {len(df)}")

    print("Этап 2: интенты и темы...")
    df = annotate(df)
    stats = topic_stats(df)
    clusters = cluster_unclassified(df)
    stats.to_csv(REPORT_DIR / "topic_stats.csv", index=False)
    clusters.to_csv(REPORT_DIR / "unclassified_clusters.csv", index=False)
    print(stats[["topic", "calls", "escalation_rate"]].to_string(index=False))

    print("Этап 3: извлечение пар вопрос-ответ...")
    pairs = extract_qa_pairs(df)
    print(f"  сырых пар: {len(pairs)}")
    faq = deduplicate_and_pick(pairs)
    print(f"  после дедупликации: {len(faq)}")
    if args.llm:
        from src.stage3_faq import llm_polish

        print("Этап 3 (LLM): канонические формулировки...")
        faq = llm_polish(faq)

    print("Этап 4: загрузка в БД...")
    conn = build_db(faq)
    export_json(faq)
    n = conn.execute("SELECT COUNT(*) FROM faq_items").fetchone()[0]
    print(f"  записей в faq.db: {n}; JSON: {FAQ_JSON}")

    print("Отчет: графики...")
    make_charts(stats, REPORT_DIR)

    print("\nГотово. Артефакты:")
    print(f"  {DB_PATH}")
    print(f"  {FAQ_JSON}")
    print(f"  {REPORT_DIR / 'topic_stats.csv'}")
    print(f"  {REPORT_DIR / 'img' / 'top10_topics.png'}, top5_pain.png")


if __name__ == "__main__":
    main()
