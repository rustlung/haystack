"""
Haystack 2.x RAG-менеджер: Pinecone + OpenAI embeddings + OpenAIGenerator + Agent.
В Pinecone сохраняются только тексты пользователя (namespace=user_{user_id}).
Ответы бота не сохраняются.

API строго по документации Haystack 2.x:
- https://docs.haystack.deepset.ai/docs/installation
- https://docs.haystack.deepset.ai/docs/get-started
- https://docs.haystack.deepset.ai/docs/pinecone-document-store
- https://docs.haystack.deepset.ai/docs/agents
Не используется: farm-haystack, haystack.nodes, LangChain.
"""

from __future__ import annotations

import os
from typing import Any

import requests
from dotenv import load_dotenv
from loguru import logger
from openai import OpenAI

from haystack import Document, Pipeline
from haystack.components.agents import Agent
from haystack.components.embedders import OpenAIDocumentEmbedder, OpenAITextEmbedder
from haystack.components.builders import PromptBuilder
from haystack.components.generators import OpenAIGenerator
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage
from haystack.document_stores.types import DuplicatePolicy
from haystack.utils import Secret
from haystack.tools import tool, Tool

from haystack_integrations.document_stores.pinecone import PineconeDocumentStore
from haystack_integrations.components.retrievers.pinecone import PineconeEmbeddingRetriever

load_dotenv()

# Размерность эмбеддингов OpenAI (text-embedding-ada-002 / text-embedding-3-small)
OPENAI_EMBEDDING_DIM = 1536

DEFAULT_INDEX = "haystack"
RAG_TOP_K = 5
RAG_PROMPT_TEMPLATE = """Используй только следующий контекст для ответа. Если в контексте нет ответа — скажи об этом.

Контекст:
{% for doc in documents %}
- {{ doc.content }}
{% endfor %}

Вопрос: {{ query }}

Ответ:"""


# --- Инструменты агента ---

DOG_FACTS_URL = "https://dog-api.kinduff.com/api/facts"
DOG_FACTS_FALLBACK_URL = "https://some-random-api.com/facts/dog"
DOG_IMAGE_URL = "https://dog.ceo/api/breeds/image/random"
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
VISION_PROMPT = (
    "Describe the dog in this image: breed (or best guess), appearance, "
    "and a brief history of the breed in 2–3 sentences."
)


def _fetch_dog_fact_kinduff() -> str | None:
    """Пытается получить факт с dog-api.kinduff.com. Возвращает факт или None."""
    r = requests.get(DOG_FACTS_URL, timeout=10)
    r.raise_for_status()
    data = r.json()
    facts = data.get("facts") or []
    return facts[0] if facts else None


def _fetch_dog_fact_fallback() -> str | None:
    """Запасной API: some-random-api. Возвращает факт или None."""
    r = requests.get(DOG_FACTS_FALLBACK_URL, timeout=10)
    r.raise_for_status()
    data = r.json()
    return data.get("fact") or None


def _get_breed_fact_from_llm(breed: str) -> str:
    """Один короткий факт о породе через OpenAI (для запросов о конкретной породе)."""
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": f"Дай один короткий интересный фактический факт о породе собак «{breed}». "
                "Только одно предложение, на русском. Только проверенные факты, без выдумок.",
            }
        ],
        max_tokens=150,
    )
    text = (resp.choices[0].message.content or "").strip()
    return text or f"Не удалось сформировать факт о породе {breed}."


def _get_random_dog_fact_impl(breed: str = "") -> str:
    """Факт о собаках: если указана порода — факт о ней (LLM), иначе — случайный из API."""
    breed = (breed or "").strip()
    logger.debug("get_random_dog_fact: вызов, breed={!r}", breed if breed else "(случайный)")
    if breed:
        try:
            fact = _get_breed_fact_from_llm(breed)
            logger.debug("get_random_dog_fact: факт о породе, длина={}", len(fact))
            return fact
        except Exception as e:
            logger.exception("get_random_dog_fact (порода): {}", e)
            return f"Ошибка при получении факта о породе {breed}: {e}"
    for name, fetcher in [("kinduff", _fetch_dog_fact_kinduff), ("fallback", _fetch_dog_fact_fallback)]:
        try:
            fact = fetcher()
            if fact:
                logger.debug("get_random_dog_fact: случайный факт через {}, длина={}", name, len(fact))
                return fact
        except Exception as e:
            logger.warning("get_random_dog_fact: {} failed: {}", name, e)
    return "Не удалось получить факт о собаках (API недоступны)."


get_random_dog_fact = Tool(
    name="get_random_dog_fact",
    description="Возвращает факт о собаках. Если пользователь просит факт о КОНКРЕТНОЙ породе (доберман, лабрадор, овчарка и т.д.) — обязательно передай породу в параметре breed. Иначе передай пустую строку для случайного факта.",
    parameters={
        "type": "object",
        "properties": {
            "breed": {
                "type": "string",
                "description": "Порода собаки: доберман, лабрадор, немецкая овчарка, такса и т.д. Укажи, если пользователь просит факт именно о этой породе. Иначе оставь пустым.",
            },
        },
        "required": [],
    },
    function=_get_random_dog_fact_impl,
)


def _infer_country_code_for_geocoding(city: str) -> str | None:
    """Если в запросе кириллица — ищем в России (RU), чтобы Москва не превращалась в Москву из Таджикистана/США."""
    if not city or not city.strip():
        return None
    for char in city:
        if "\u0400" <= char <= "\u04FF":  # кириллица
            return "RU"
    return None


def _get_weather_impl(city: str) -> str:
    """Возвращает текущую погоду в указанном городе (Open-Meteo). При нескольких совпадениях берётся город с наибольшим населением. Запрос на кириллице ограничивается Россией (RU)."""
    try:
        params: dict[str, str | int] = {"name": city, "count": 20, "language": "en"}
        country_code = _infer_country_code_for_geocoding(city)
        if country_code:
            params["countryCode"] = country_code
            logger.debug("get_weather: кириллица в запросе, countryCode={}", country_code)
        geo = requests.get(GEOCODING_URL, params=params, timeout=10)
        geo.raise_for_status()
        results = (geo.json() or {}).get("results") or []
        if not results:
            return f"Город не найден: {city}"
        # При нескольких городах с одним именем берём с макс. населением
        results = sorted(results, key=lambda r: r.get("population") or 0, reverse=True)
        chosen = results[0]
        lat = chosen["latitude"]
        lon = chosen["longitude"]
        name = chosen.get("name", city)
        country = chosen.get("country") or chosen.get("country_code") or ""
        if country:
            name = f"{name}, {country}"
        else:
            # код страны есть почти всегда — показываем для однозначности
            cc = chosen.get("country_code", "")
            if cc:
                name = f"{name} ({cc})"
        logger.debug(
            "get_weather: {!r} -> {} ({}), lat={}, lon={}",
            city, name, country or chosen.get("country_code") or "-", lat, lon,
        )
        fc = requests.get(
            FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m",
            },
            timeout=10,
        )
        fc.raise_for_status()
        cur = (fc.json() or {}).get("current") or {}
        temp = cur.get("temperature_2m")
        humidity = cur.get("relative_humidity_2m")
        code = cur.get("weather_code", 0)
        wind = cur.get("wind_speed_10m")
        parts = [f"Погода в {name}: температура {temp} °C"]
        if humidity is not None:
            parts.append(f"влажность {humidity}%")
        if wind is not None:
            parts.append(f"ветер {wind} км/ч")
        if code is not None:
            parts.append(f"код погоды {code}")
        logger.debug("get_weather: {} -> {} °C", name, temp)
        return ", ".join(parts)
    except Exception as e:
        logger.exception("get_weather: {}", e)
        return f"Ошибка погоды для {city}: {e}"


get_weather = Tool(
    name="get_weather",
    description="Возвращает текущую погоду в указанном городе (Open-Meteo). Вызывай только если пользователь спрашивает про погоду.",
    parameters={
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "Название города на любом языке, например Berlin или Москва",
            },
        },
        "required": ["city"],
    },
    function=_get_weather_impl,
)


def _get_random_dog_image_with_analysis_impl() -> str:
    """Получить случайную картинку собаки, отправить в OpenAI Vision, вернуть описание породы и краткую историю."""
    try:
        r = requests.get(DOG_IMAGE_URL, timeout=10)
        r.raise_for_status()
        data = r.json()
        image_url = (data.get("message") or "").strip()
        if not image_url:
            return "Не удалось получить ссылку на изображение собаки."
        logger.debug("get_random_dog_image_with_analysis: image_url={}", image_url[:60])
        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": VISION_PROMPT},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }
            ],
            max_tokens=400,
        )
        text = (resp.choices[0].message.content or "").strip()
        if not text:
            return "Не удалось получить описание изображения."
        # Возвращаем URL и описание, чтобы бот мог показать картинку в чате
        return f"IMAGE_URL:{image_url}\n\nОПИСАНИЕ:\n{text}"
    except Exception as e:
        logger.exception("get_random_dog_image_with_analysis: {}", e)
        return f"Ошибка анализа изображения собаки: {e}"


# Обёртка без параметров для @tool (tool вызывается без аргументов)
@tool
def get_random_dog_image_with_analysis() -> str:
    """Получает случайное фото собаки, анализирует его через OpenAI Vision и возвращает описание породы и краткую историю. Вызывай только если пользователь просит картинку/фото собаки с описанием или анализом породы по изображению."""
    return _get_random_dog_image_with_analysis_impl()


AGENT_SYSTEM_PROMPT = """Правило по фактам о собаках: при запросе факта о собаках вызывай get_random_dog_fact. Если пользователь просит факт о КОНКРЕТНОЙ породе (доберман, лабрадор, немецкая овчарка, такса и т.д.) — передавай эту породу в параметре breed, чтобы получить факт именно о ней. Если порода не указана — вызывай без breed (случайный факт).

Ты полезный ассистент. Контекст из сообщений пользователя передан ниже. Инструменты:

1) get_random_dog_fact(breed) — факт о собаках. Параметр breed: укажи породу (доберман, лабрадор, овчарка…), если пользователь просит факт о конкретной породе; иначе не передавай или пустая строка.

2) get_random_dog_image_with_analysis — случайное фото собаки + описание породы. Вызывай при запросе картинки/фото собаки. В ответе сохраняй IMAGE_URL и описание.

3) get_weather(city) — погода в городе. Вызывай при вопросе про погоду.

Для фактов о собаках — только get_random_dog_fact, с breed при запросе о породе. Отвечай кратко."""


class HaystackManager:
    """
    Подключение к Pinecone, Retriever и Generator (Haystack 2.x).
    Сохраняет в Pinecone только сообщения пользователя; ответы бота не сохраняются.
    Namespace: user_{user_id}.
    """

    def __init__(
        self,
        *,
        index: str = DEFAULT_INDEX,
        dimension: int = OPENAI_EMBEDDING_DIM,
        api_key_pinecone: str | None = None,
        api_key_openai: str | None = None,
    ) -> None:
        self._index = index
        self._dimension = dimension
        self._api_key_pinecone = api_key_pinecone or os.environ.get("PINECONE_API_KEY")
        self._api_key_openai = api_key_openai or os.environ.get("OPENAI_API_KEY")
        self._openai_secret = (
            Secret.from_token(self._api_key_openai)
            if self._api_key_openai
            else Secret.from_env_var("OPENAI_API_KEY")
        )
        self._pinecone_secret = (
            Secret.from_token(self._api_key_pinecone)
            if self._api_key_pinecone
            else Secret.from_env_var("PINECONE_API_KEY")
        )

        self._document_embedder = OpenAIDocumentEmbedder(api_key=self._openai_secret)
        if hasattr(self._document_embedder, "warm_up"):
            self._document_embedder.warm_up()

        # Генератор создаём заново в ask(): компоненты нельзя добавлять в несколько Pipeline

        # Агент с инструментами (system_prompt подставляется с контекстом в ask_agent)
        chat_generator = OpenAIChatGenerator(
            model="gpt-4o-mini",
            api_key=self._openai_secret,
        )
        self._agent = Agent(
            chat_generator=chat_generator,
            tools=[get_random_dog_fact, get_weather, get_random_dog_image_with_analysis],
            system_prompt="",  # полный промпт с контекстом передаётся в ask_agent
            exit_conditions=["text"],
        )

        # Кэш document store по user_id (namespace), чтобы не создавать лишние соединения
        self._stores: dict[str, PineconeDocumentStore] = {}

        logger.info(
            "HaystackManager инициализирован: index={}, dimension={}",
            self._index,
            self._dimension,
        )

    def _get_document_store(self, user_id: str) -> PineconeDocumentStore:
        """Document store для пользователя с namespace=user_{user_id}."""
        ns = f"user_{user_id}"
        if ns not in self._stores:
            self._stores[ns] = PineconeDocumentStore(
                index=self._index,
                namespace=ns,
                dimension=self._dimension,
                api_key=self._pinecone_secret,
            )
            logger.debug("Создан document store для namespace={}", ns)
        return self._stores[ns]

    def add_user_message(self, text: str, user_id: str) -> None:
        """
        Сохраняет только текст пользователя в Pinecone (namespace=user_{user_id}).
        Ответы бота не сохраняются.
        """
        text = (text or "").strip()
        if not text:
            logger.warning("add_user_message: пустой text для user_id={}", user_id)
            return

        store = self._get_document_store(user_id)
        doc = Document(content=text)
        docs_with_embeddings = self._document_embedder.run(documents=[doc])
        documents = docs_with_embeddings.get("documents") or []

        if not documents:
            logger.warning("Эмбеддинг не получен для user_id={}", user_id)
            return

        written = store.write_documents(documents, policy=DuplicatePolicy.OVERWRITE)
        logger.debug("В Pinecone записано сообщений пользователя: {} (user_id={})", written, user_id)

    def ask(self, question: str, user_id: str, top_k: int = RAG_TOP_K) -> str:
        """
        Извлекает top_k документов пользователя, передаёт в generator, возвращает ответ.
        """
        question = (question or "").strip()
        if not question:
            logger.warning("ask: пустой question для user_id={}", user_id)
            return ""

        store = self._get_document_store(user_id)
        retriever = PineconeEmbeddingRetriever(document_store=store, top_k=top_k)
        text_embedder = OpenAITextEmbedder(api_key=self._openai_secret)
        if hasattr(text_embedder, "warm_up"):
            text_embedder.warm_up()
        prompt_builder = PromptBuilder(
            template=RAG_PROMPT_TEMPLATE,
            required_variables=["documents", "query"],
        )
        generator = OpenAIGenerator(api_key=self._openai_secret)

        pipeline = Pipeline()
        pipeline.add_component("text_embedder", text_embedder)
        pipeline.add_component("retriever", retriever)
        pipeline.add_component("prompt_builder", prompt_builder)
        pipeline.add_component("generator", generator)

        pipeline.connect("text_embedder.embedding", "retriever.query_embedding")
        pipeline.connect("retriever.documents", "prompt_builder.documents")
        pipeline.connect("prompt_builder.prompt", "generator.prompt")

        # Retriever ожидает query_embedding как list[float]; text_embedder выдаёт один вектор
        result: dict[str, Any] = pipeline.run(
            {
                "text_embedder": {"text": question},
                "prompt_builder": {"query": question},
            }
        )

        replies = result.get("generator", {}).get("replies") or []
        if not replies:
            logger.warning("Generator не вернул ответ для user_id={}", user_id)
            return ""

        answer = replies[0].strip() if isinstance(replies[0], str) else str(replies[0]).strip()
        logger.debug("ask: ответ для user_id={}, длина={}", user_id, len(answer))
        return answer

    def ask_agent(
        self,
        question: str,
        user_id: str,
        top_k: int = RAG_TOP_K,
    ) -> str:
        """
        Агент с учётом контекста Pinecone и инструментами.
        Извлекает top_k документов пользователя, передаёт контекст в системный промпт,
        при необходимости вызывает инструменты (факт о собаках, погода, анализ фото собаки),
        возвращает финальный ответ.
        """
        question = (question or "").strip()
        if not question:
            logger.warning("ask_agent: пустой question для user_id={}", user_id)
            return ""

        store = self._get_document_store(user_id)
        retriever = PineconeEmbeddingRetriever(document_store=store, top_k=top_k)
        text_embedder = OpenAITextEmbedder(api_key=self._openai_secret)
        if hasattr(text_embedder, "warm_up"):
            text_embedder.warm_up()

        emb_result = text_embedder.run(text=question)
        embedding = emb_result.get("embedding")
        if not embedding:
            logger.warning("ask_agent: не получен эмбеддинг для question")
            context_block = ""
        else:
            ret_result = retriever.run(query_embedding=embedding, top_k=top_k)
            docs = ret_result.get("documents") or []
            if docs:
                context_block = "\n".join(f"- {d.content}" for d in docs)
                logger.debug("ask_agent: загружено {} документов контекста", len(docs))
            else:
                context_block = "(нет сохранённых сообщений)"

        system_with_context = (
            AGENT_SYSTEM_PROMPT
            + "\n\nКонтекст из сохранённых сообщений пользователя (используй при ответе, если релевантно):\n"
            + context_block
        )
        messages = [ChatMessage.from_user(question)]

        result = self._agent.run(
            messages=messages,
            system_prompt=system_with_context,
        )
        last_message = result.get("last_message")
        if not last_message:
            logger.warning("ask_agent: агент не вернул ответ")
            return ""
        answer = (last_message.text if hasattr(last_message, "text") else str(last_message)).strip()
        logger.debug("ask_agent: ответ для user_id={}, длина={}", user_id, len(answer))
        return answer


def _run_test() -> None:
    """Проверка при прямом запуске файла."""
    import sys

    if not os.environ.get("PINECONE_API_KEY") or not os.environ.get("OPENAI_API_KEY"):
        logger.error(
            "Для теста задайте PINECONE_API_KEY и OPENAI_API_KEY в окружении или в .env"
        )
        sys.exit(1)

    manager = HaystackManager(index="haystack-test", dimension=OPENAI_EMBEDDING_DIM)
    user_id = "test_user_1"

    manager.add_user_message("Python — язык программирования. Версия 3.12 вышла в 2023.", user_id)
    manager.add_user_message("Haystack — фреймворк для RAG и поиска от deepset.", user_id)

    reply = manager.ask("Что такое Haystack?", user_id, top_k=5)
    logger.info("Тест ask() ответ: {}", reply)
    print("Ответ (ask):", reply)

    # Тест агента (может вызвать инструменты при запросе про погоду/собак)
    agent_reply = manager.ask_agent("Какая погода в Берлине?", user_id, top_k=5)
    logger.info("Тест ask_agent() ответ: {}", agent_reply)
    print("Ответ (ask_agent):", agent_reply)


if __name__ == "__main__":
    _run_test()
