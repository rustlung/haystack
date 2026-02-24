"""
Telegram-бот на PyTelegramBotAPI с HaystackManager.
Текстовые сообщения сохраняются в Pinecone и обрабатываются через ask_agent() (RAG + инструменты: погода, факты о собаках, картинка с описанием породы).
Команды /start и /help не сохраняются.
"""

import os
import re
import sys

from dotenv import load_dotenv
from loguru import logger
import telebot

from haystack_manager import HaystackManager

load_dotenv()

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")


def create_bot() -> telebot.TeleBot:
    if not TELEGRAM_BOT_TOKEN:
        logger.error("Задайте TELEGRAM_BOT_TOKEN в окружении или в .env")
        sys.exit(1)
    return telebot.TeleBot(TELEGRAM_BOT_TOKEN)


# Один экземпляр менеджера при старте
manager = HaystackManager()
bot = create_bot()


@bot.message_handler(commands=["start"])
def cmd_start(message: telebot.types.Message) -> None:
    """Команда /start — не сохраняется в Pinecone."""
    bot.reply_to(
        message,
        "Привет! Пиши мне сообщения — я сохраню контекст и буду отвечать на основе твоих данных и RAG.",
    )
    logger.debug("Команда /start от user_id={}", message.from_user.id)


@bot.message_handler(commands=["help"])
def cmd_help(message: telebot.types.Message) -> None:
    """Команда /help — не сохраняется в Pinecone."""
    bot.reply_to(
        message,
        "Команды:\n"
        "/start — приветствие\n"
        "/help — эта справка\n\n"
        "Любой другой текст сохраняется в историю. Ответы строятся по контексту (RAG) и при необходимости вызываются инструменты: погода, факты о собаках, картинка собаки с описанием породы.",
    )
    logger.debug("Команда /help от user_id={}", message.from_user.id)


@bot.message_handler(func=lambda m: True, content_types=["text"])
def handle_text(message: telebot.types.Message) -> None:
    """Текстовое сообщение: сохранить в Pinecone, вызвать ask_agent() (RAG + инструменты), отправить ответ."""
    text = (message.text or "").strip()
    if not text:
        logger.debug("Пустое сообщение от user_id={}, игнорируем", message.from_user.id)
        return
    # Команды не сохраняем и не обрабатываем как RAG
    if text.startswith("/"):
        logger.debug("Сообщение — команда, не сохраняем: {}", text.split()[0])
        return

    user_id = str(message.from_user.id)
    try:
        manager.add_user_message(text, user_id)
        reply = manager.ask_agent(text, user_id)
        if not reply:
            bot.reply_to(message, "Не удалось сформировать ответ.")
            return
        # Если в ответе есть ссылка на фото собаки (результат тулза) — отправляем картинку в чат
        dog_image_match = re.search(r"https://images\.dog\.ceo/[^\s\)\]\>]+", reply)
        if dog_image_match:
            image_url = dog_image_match.group(0).rstrip(".,;:")
            try:
                bot.send_photo(message.chat.id, image_url, reply_to_message_id=message.message_id)
            except Exception as send_err:
                logger.warning("Не удалось отправить фото: {}", send_err)
        bot.reply_to(message, reply)
    except Exception as e:
        logger.exception("Ошибка при обработке сообщения от user_id={}: {}", user_id, e)
        bot.reply_to(message, "Произошла ошибка. Попробуй позже.")


def main() -> None:
    logger.info("Запуск бота (HaystackManager готов)")
    bot.infinity_polling()


if __name__ == "__main__":
    main()
