"""Отправка запросов на Ollama HTTP API и формирование отчёта инференса."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import requests

from prompts import DEFAULT_PROMPTS

CSV_COLUMNS = ["Запрос к LLM", "Вывод LLM"]


def parse_args() -> argparse.Namespace:
    """Разбор параметров запуска инференса."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434", help="Базовый URL Ollama")
    parser.add_argument("--model", default="qwen2.5:0.5b", help="Имя модели в Ollama")
    parser.add_argument("--timeout", type=int, default=120, help="Таймаут HTTP-запроса, секунд")
    parser.add_argument("--output-dir", default="reports", help="Каталог для сохранения отчёта")
    parser.add_argument(
        "--prompts-file",
        default="",
        help="TXT-файл с запросами, по одному на строку",
    )
    return parser.parse_args()


def load_prompts(prompts_file: str) -> list[str]:
    """Загрузка десяти запросов из файла или использование значений по умолчанию."""
    if not prompts_file:
        return list(DEFAULT_PROMPTS)

    path = Path(prompts_file)
    if not path.exists():
        raise FileNotFoundError(f"Файл с запросами не найден: {path}")

    prompts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(prompts) < 10:
        raise ValueError("Файл с запросами содержит менее 10 непустых строк")
    return prompts[:10]


def check_ollama(base_url: str, timeout: int) -> set[str]:
    """Проверка доступности Ollama-сервера и получение списка доступных моделей."""
    response = requests.get(f"{base_url}/api/tags", timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    models = payload.get("models", [])
    return {str(item.get("name", "")).strip() for item in models if item.get("name")}


def ask_model(base_url: str, model: str, prompt: str, timeout: int) -> str:
    """Отправка одного запроса в Ollama API и возврат текстового ответа."""
    payload = {"model": model, "prompt": prompt, "stream": False}
    response = requests.post(
        f"{base_url}/api/generate",
        headers={"Content-Type": "application/json"},
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        timeout=timeout,
    )
    response.raise_for_status()
    body = response.json()
    return str(body.get("response", "")).strip()


def run_inference(base_url: str, model: str, prompts: Iterable[str], timeout: int) -> list[dict[str, str]]:
    """Выполнение инференса для всех запросов с формированием строк отчёта."""
    rows: list[dict[str, str]] = []
    for prompt in prompts:
        try:
            response = ask_model(base_url=base_url, model=model, prompt=prompt, timeout=timeout)
        except requests.RequestException as error:
            response = f"ОШИБКА: {error}"
        rows.append({"prompt": prompt, "response": response})
    return rows


def write_csv(rows: list[dict[str, str]], output_path: Path) -> None:
    """Сохранение отчёта инференса в CSV (две колонки: запрос и ответ)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(
            {
                CSV_COLUMNS[0]: row["prompt"],
                CSV_COLUMNS[1]: row["response"],
            }
            for row in rows
        )


def write_markdown(rows: list[dict[str, str]], output_path: Path, model: str) -> None:
    """Сохранение отчёта инференса в markdown-таблицу из двух колонок."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# Лабораторная работа 2 (NLP, оценка 3)",
        "",
        f"- Модель: `{model}`",
        f"- Дата и время формирования отчёта: {timestamp}",
        "",
        "| Запрос к LLM | Вывод LLM |",
        "|---|---|",
    ]

    for row in rows:
        prompt = row["prompt"].replace("|", "\\|").replace("\n", " ")
        response = row["response"].replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {prompt} | {response} |")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Точка входа инференса Qwen2.5:0.5b через Ollama HTTP API."""
    args = parse_args()
    prompts = load_prompts(args.prompts_file)

    available_models = check_ollama(base_url=args.base_url, timeout=args.timeout)
    if args.model not in available_models:
        raise ValueError(
            f"Модель '{args.model}' отсутствует в Ollama. "
            f"Доступные модели: {', '.join(sorted(available_models)) or 'нет'}"
        )
    rows = run_inference(
        base_url=args.base_url,
        model=args.model,
        prompts=prompts,
        timeout=args.timeout,
    )

    output_dir = Path(args.output_dir)
    csv_path = output_dir / "inference_report.csv"
    md_path = output_dir / "inference_report.md"

    write_csv(rows, csv_path)
    write_markdown(rows, md_path, model=args.model)

    print(f"CSV-отчёт сохранён: {csv_path}")
    print(f"Markdown-отчёт сохранён: {md_path}")


if __name__ == "__main__":
    main()
