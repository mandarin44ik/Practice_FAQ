"""Этап 1. Загрузка и очистка данных.

- чтение parquet-выгрузки звонков;
- отфильтровывание технических сбоев (короткие/пустые диалоги, error=True);
- разбиение диалога на роли (Абитуриент / Сотрудник);
- маскирование персональных данных (PII): ФИО, телефоны, e-mail.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from .config import DATA_PATH, MIN_DIALOG_LEN

TURN_RE = re.compile(r"^(Абитуриент|Сотрудник):\s*", re.M)

# PII: ФИО (два-три слова с заглавной после маркеров), телефоны, почта
PHONE_RE = re.compile(r"(?:\+7|8)[\s\-()]*\d{3}[\s\-()]*\d{3}[\s\-()]*\d{2}[\s\-()]*\d{2}")
EMAIL_RE = re.compile(r"[\w.\-]+@[\w\-]+\.[\w.]+")
NAME_AFTER_RE = re.compile(
    r"(?:меня зовут|фио|фамилия|зовут)[,:]?\s+([А-ЯЁ][а-яё]+(?:\s+[А-ЯЁ][а-яё]+){0,2})",
    re.IGNORECASE,
)


@dataclass
class Turn:
    role: str  # "Абитуриент" | "Сотрудник"
    text: str


def mask_pii(text: str) -> str:
    """Маскирует персональные данные в тексте."""
    text = PHONE_RE.sub("[ТЕЛЕФОН]", text)
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = NAME_AFTER_RE.sub(lambda m: m.group(0).replace(m.group(1), "[ФИО]"), text)
    return text


def parse_turns(cleaned_dialog: str) -> list[Turn]:
    """Разбивает cleaned_dialog на реплики по ролям."""
    parts = TURN_RE.split(cleaned_dialog)
    turns: list[Turn] = []
    # split даёт [префикс, роль1, текст1, роль2, текст2, ...]
    for i in range(1, len(parts) - 1, 2):
        role, text = parts[i], parts[i + 1].strip()
        text = re.sub(r"\s+", " ", text)
        if text:
            turns.append(Turn(role=role, text=mask_pii(text)))
    return turns


def load_calls(path=DATA_PATH) -> pd.DataFrame:
    """Загружает выгрузку и отбрасывает технические сбои."""
    df = pd.read_parquet(path)
    df = df[~df["error"].fillna(False)].copy()
    df["dialog_len"] = df["cleaned_dialog"].str.len()
    df = df[df["dialog_len"] >= MIN_DIALOG_LEN]
    df = df.drop_duplicates(subset="uniqueid")
    df["turns"] = df["cleaned_dialog"].map(parse_turns)
    df["n_turns"] = df["turns"].map(len)
    df = df[df["n_turns"] >= 4]  # диалоги из пары «алло-алло» нам не нужны
    return df.reset_index(drop=True)


if __name__ == "__main__":
    df = load_calls()
    print(f"Загружено диалогов после очистки: {len(df)}")
    print(f"Среднее число реплик: {df.n_turns.mean():.1f}")
