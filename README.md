# Лабораторная работа 2 (NLP, оценка 3)

Репозиторий содержит реализацию инференса модели `qwen2.5:0.5b` через Ollama HTTP API и формирование отчёта по 10 запросам.
Скрипты выполняются из корня репозитория `lab2-nlp-ollama`.

## Содержимое
- `app/prompts.py` — набор из 10 запросов по умолчанию.
- `app/run_inference.py` — отправка запросов на Ollama и сохранение отчёта.
- `reports/` — итоговые отчёты инференса.

## Подготовка окружения
### Установка Ollama и модели
```bash
ollama pull qwen2.5:0.5b
ollama serve
```

Проверка наличия модели:
```bash
ollama list
```

### Установка Python-зависимостей
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Выполнение инференса
```bash
python app/run_inference.py --base-url http://127.0.0.1:11434 --model qwen2.5:0.5b
```

Формируемые файлы:
- `reports/inference_report.csv`
- `reports/inference_report.md`

Оба отчёта содержат две колонки:
1. Запрос к LLM
2. Соответствующий вывод LLM

## Проверка HTTP-доступа Ollama через curl
```bash
curl http://127.0.0.1:11434/api/generate \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"qwen2.5:0.5b\",\"prompt\":\"Тестовый запрос\",\"stream\":false}"
```
