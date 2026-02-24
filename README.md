# Haystack RAG + Telegram-бот

RAG-проект на **Haystack 2.x**: Pinecone, эмбеддинги и генерация OpenAI, агент с инструментами. Telegram-бот сохраняет сообщения в Pinecone и отвечает через агента (RAG + инструменты).

## Возможности

- **HaystackManager** — работа с Pinecone и RAG:
  - `add_user_message(text, user_id)` — сохранение текста пользователя в Pinecone (namespace `user_{user_id}`);
  - `ask(question, user_id)` — ответ только по контексту (top_k документов + OpenAIGenerator);
  - `ask_agent(question, user_id)` — ответ с учётом контекста и вызова инструментов при необходимости.
- **Инструменты агента:**
  - **Факт о собаках** — случайный факт из API или факт о конкретной породе (доберман, лабрадор и т.д.) через LLM.
  - **Погода** — Open-Meteo; при запросе на кириллице (Москва, Самара) поиск ограничен Россией (RU); в ответе указывается город и страна.
  - **Картинка собаки** — случайное фото (Dog API) + описание породы (OpenAI Vision); бот отправляет фото в чат и текст.
- **Telegram-бот** — текстовые сообщения сохраняются в Pinecone и обрабатываются через `ask_agent()`; команды `/start` и `/help` не сохраняются.

## Требования

- Python 3.10+
- Аккаунты и ключи: Telegram Bot, Pinecone, OpenAI.

## Установка

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/macOS
pip install -r requirements.txt
```

## Переменные окружения

Скопируйте шаблон и заполните значения:

```bash
copy .env.example .env         # Windows
# cp .env.example .env        # Linux/macOS
```

| Переменная | Назначение |
|------------|------------|
| `TELEGRAM_BOT_TOKEN` | Токен бота Telegram (для `bot.py`) |
| `PINECONE_API_KEY` | Ключ API Pinecone |
| `OPENAI_API_KEY` | Ключ API OpenAI (эмбеддинги, генератор, агент, Vision) |

## Запуск

**Telegram-бот:**

```bash
python bot.py
```

Сообщения сохраняются в Pinecone, ответ строится через агента (контекст + инструменты по запросу).

**Тест HaystackManager (RAG + агент):**

```bash
python haystack_manager.py
```

Скрипт при прямом запуске:
1. Добавляет два сообщения пользователя в Pinecone (индекс `haystack-test`);
2. Вызывает `ask("Что такое Haystack?", ...)` и выводит ответ по контексту;
3. Вызывает `ask_agent("Какая погода в Берлине?", ...)` — агент вызывает инструмент погоды и выводит ответ.

## Примеры для ручной проверки

После того как в Pinecone есть данные пользователя (через бота или тест выше), можно проверить так.

**В Telegram-боте:**

1. `/start`, `/help` — приветствие и справка (в Pinecone не сохраняются).
2. «Меня зовут Алекс, живу в Москве» — сохранится, ответ по контексту.
3. «Как меня зовут?» — ответ по сохранённому контексту.
4. «Какая погода в Москве?» — вызов инструмента погоды; в ответе город и страна (для запросов на кириллице — Россия).
5. «Дай факт о доберманах» — факт о породе через инструмент.
6. «Покажи картинку собаки и опиши породу» — фото в чат + описание (Vision).

**Инструменты:**

| Инструмент | Пример запроса |
|------------|----------------|
| Факт о собаках (с породой или случайный) | «Дай факт о собаках», «Интересный факт о лабрадорах» |
| Погода (город + страна в ответе) | «Погода в Москве», «Какая погода в Берлине?» |
| Картинка собаки + описание | «Покажи фото собаки с описанием породы» |

**В коде (интерактивно или в скрипте):**

```python
from haystack_manager import HaystackManager

manager = HaystackManager()

# Один пользователь
user_id = "user_123"
manager.add_user_message("Python 3.12 вышел в октябре 2023.", user_id)
manager.add_user_message("Haystack — фреймворк для RAG от deepset.", user_id)

# RAG без агента
print(manager.ask("Когда вышел Python 3.12?", user_id))

# С агентом (может вызвать инструменты)
print(manager.ask_agent("Погода в Лондоне?", user_id))

# Факт о собаках (случайный или о породе)
print(manager.ask_agent("Дай факт о собаках", user_id))
print(manager.ask_agent("Интересный факт о доберманах", user_id))

# Погода (для кириллицы — поиск в РФ)
print(manager.ask_agent("Погода в Москве", user_id))

# Картинка собаки + описание породы
print(manager.ask_agent("Покажи картинку собаки и опиши породу", user_id))
```

## Структура проекта

```
haystack/
├── .env              # Секреты (не коммитить)
├── .env.example      # Шаблон переменных
├── .gitignore
├── README.md
├── requirements.txt
├── haystack_manager.py   # RAG + Pinecone + агент с инструментами
└── bot.py                # Telegram-бот на PyTelegramBotAPI
```

## Стек

- **Haystack 2.x** (haystack-ai), Pinecone (pinecone-haystack), OpenAI (эмбеддинги, генератор, Vision)
- **PyTelegramBotAPI**, **Loguru**, **python-dotenv**, **requests**
