"""Этап 3. Генерация пар «Вопрос-Ответ».

Из каждого диалога извлекаются пары: вопросная реплика абитуриента +
ответ оператора, следующий за ней. Затем пары группируются по темам,
дедуплицируются (TF-IDF близость), и из каждой группы выбирается
лучший представитель по эвристике качества (confidence_score).

При подключении LLM финальная формулировка ответа генерируется промптом
FAQ_GEN_PROMPT (prompts.py) поверх извлеченных из звонков фактов.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import NOISE_PATTERNS
from . import llm_client
from .prompts import FAQ_GEN_PROMPT

QUESTION_MARKERS = [
    "подскажите", "скажите", "хотела узнать", "хотел узнать", "хотела уточнить", "хотел уточнить",
    "вопрос", "как ", "когда", "где ", "сколько", "можно ли", "можно ", "есть ли",
    "какой", "какая", "какие", "что делать", "куда", "зачем", "почему", "а если", "а вдруг",
    "интересует", "уточнить", "узнать",
]

BAD_ANSWER_MARKERS = [
    "не знаю", "не могу подсказать", "не подскажу", "затрудняюсь",
    "перезвоните", "я вам перезвоню",
]

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _clean_text(t: str) -> str:
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _is_question(sentence: str) -> bool:
    s = sentence.lower().strip()
    if re.match(r"^(да|нет|ага|ну|так|хорошо|понятно|ладно)[,.\s]", s) and "?" not in sentence:
        return False  # подтверждение, а не вопрос
    if "?" in sentence:
        return True
    return any(m in s for m in QUESTION_MARKERS) and len(sentence) > 25


def _truncate_at_sentence(text: str, max_len: int = 700) -> str:
    """Обрезает текст по границе последнего полного предложения."""
    if len(text) <= max_len:
        return text
    cut = text[:max_len]
    m = list(re.finditer(r"[.!?…]\s", cut))
    if m:
        return cut[: m[-1].end()].strip()
    return cut.rsplit(" ", 1)[0].strip() + "…"


def _strip_noise(text: str) -> str:
    """Убирает приветствия/прощания из начала и конца реплики."""
    t = text
    for p in NOISE_PATTERNS:
        t = re.sub(rf"(?i)\b{re.escape(p)}[,.!]?", "", t)
    return re.sub(r"\s{2,}", " ", t).strip(" ,.!")


def extract_qa_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Извлекает пары вопрос-ответ из диалогов."""
    rows = []
    for _, row in df.iterrows():
        turns = row["turns"]
        topics = row["topics"] or ["Прочее"]
        for i, turn in enumerate(turns):
            if turn.role != "Абитуриент":
                continue
            # вопросная часть реплики абитуриента
            q_parts = [s for s in SENT_SPLIT.split(turn.text) if _is_question(s)]
            if not q_parts:
                continue
            question = _strip_noise(" ".join(q_parts))
            if len(question) < 20:
                continue
            # ответ — ближайшая следующая реплика оператора (+ её продолжение)
            answer_parts = []
            for j in range(i + 1, min(i + 4, len(turns))):
                if turns[j].role == "Сотрудник":
                    answer_parts.append(turns[j].text)
                elif answer_parts:  # дошли до следующей реплики абитуриента
                    break
            if not answer_parts:
                continue
            answer = _truncate_at_sentence(_strip_noise(" ".join(answer_parts)))
            if len(answer) < 30:
                continue
            rows.append(
                dict(
                    source_call_id=row["uniqueid"],
                    question_raw=question,
                    answer_raw=answer,
                    topic=topics[0],
                    escalated=bool(row["escalated"]),
                )
            )
    return pd.DataFrame(rows)


def _confidence(q: str, a: str, escalated: bool) -> float:
    """Эвристика качества пары 0..1."""
    score = 0.4
    if len(q) > 40:
        score += 0.1
    if 80 <= len(a) <= 700:
        score += 0.2
    if any(m in a.lower() for m in BAD_ANSWER_MARKERS):
        score -= 0.25
    if a.rstrip().endswith("?"):
        score -= 0.2  # ответ заканчивается встречным вопросом — неполный
    if escalated:
        score -= 0.1
    if re.search(r"\d", a):  # конкретика: цифры, даты
        score += 0.1
    return max(0.0, min(1.0, score))


def deduplicate_and_pick(pairs: pd.DataFrame, sim_threshold: float = 0.65,
                         max_per_topic: int = 30, min_confidence: float = 0.4) -> pd.DataFrame:
    """Группирует похожие вопросы внутри темы и выбирает лучшего представителя."""
    out = []
    for topic, g in pairs.groupby("topic"):
        if len(g) == 0:
            continue
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1).fit_transform(g["question_raw"])
        sim = cosine_similarity(vec)
        used = np.zeros(len(g), dtype=bool)
        g = g.reset_index(drop=True)
        for i in range(len(g)):
            if used[i]:
                continue
            group_idx = np.where((sim[i] >= sim_threshold) & ~used)[0]
            used[group_idx] = True
            members = g.iloc[group_idx].copy()
            members["confidence_score"] = members.apply(
                lambda r: _confidence(r.question_raw, r.answer_raw, r.escalated), axis=1
            )
            members["support"] = len(members)  # сколько раз встречался похожий вопрос
            best = members.sort_values(
                ["confidence_score", "support"], ascending=False
            ).iloc[0]
            out.append(
                dict(
                    topic=topic,
                    question=best.question_raw,
                    answer=best.answer_raw,
                    source_call_id=best.source_call_id,
                    confidence_score=round(float(best.confidence_score), 2),
                    support=int(members["support"].iloc[0]),
                )
            )
    faq = pd.DataFrame(out)
    faq = faq[faq["confidence_score"] >= min_confidence]
    faq = (
        faq.sort_values(["support", "confidence_score"], ascending=False)
        .groupby("topic")
        .head(max_per_topic)
        .reset_index(drop=True)
    )
    return faq


def llm_polish(faq: pd.DataFrame, limit: int = 60) -> pd.DataFrame:
    """Этап 3 (LLM): переписывает топ-пары каноническими формулировками.

    Для каждой пары вызывается FAQ_GEN_PROMPT: модель формулирует чистый
    вопрос абитуриента и ответ от лица университета строго по фактам диалога.
    Если LLM не настроена/недоступна — пара остается в извлеченном виде.
    """
    if not llm_client.is_configured():
        print("  LLM не настроена (нет LLM_API_KEY) — пары оставлены в извлеченном виде")
        return faq
    faq = faq.copy()
    polished = 0
    for idx, row in faq.head(limit).iterrows():
        excerpt = f"Абитуриент: {row.question}\nСотрудник: {row.answer}"
        result = llm_client.chat_json(
            FAQ_GEN_PROMPT.format(call_id=row.source_call_id, dialog_excerpt=excerpt)
        )
        if isinstance(result, dict) and result.get("question") and result.get("answer"):
            faq.at[idx, "question"] = result["question"]
            faq.at[idx, "answer"] = result["answer"]
            faq.at[idx, "confidence_score"] = min(1.0, row.confidence_score + 0.1)
            polished += 1
    print(f"  LLM обработала {polished} из {min(limit, len(faq))} топ-пар")
    return faq


if __name__ == "__main__":
    from .stage1_data import load_calls
    from .stage2_intents import annotate

    df = annotate(load_calls())
    pairs = extract_qa_pairs(df)
    print(f"Извлечено сырых пар: {len(pairs)}")
    faq = deduplicate_and_pick(pairs)
    print(f"После дедупликации: {len(faq)}")
    print(faq.groupby("topic").size().sort_values(ascending=False))
