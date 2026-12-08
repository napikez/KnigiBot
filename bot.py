import asyncio
import json
import os
from datetime import datetime
import aiohttp
import aiosqlite
from aiohttp import web
from aiogram import Bot, Dispatcher
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import CommandStart
from aiogram.types import (
    ErrorEvent,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    MenuButtonWebApp,
    Message,
    WebAppInfo,
)

BOT_TOKEN = os.getenv("BOT_TOKEN")
ADMIN_ID = int(os.getenv("ADMIN_ID", "0"))
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "")
PORT = int(os.getenv("PORT", "10000"))
WEBAPP_URL = os.getenv("WEBAPP_URL", "https://ваш-сервис.onrender.com/webapp")
DB_PATH = "books.db"

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()

db_conn: aiosqlite.Connection | None = None
http_session: aiohttp.ClientSession | None = None
cached_groq_model: str | None = None


# --- База данных ---

async def init_db():
    global db_conn
    db_conn = await aiosqlite.connect(DB_PATH)
    await db_conn.execute("PRAGMA journal_mode=WAL;")
    await db_conn.execute(
        """
        CREATE TABLE IF NOT EXISTS books (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            author TEXT NOT NULL,
            summary TEXT NOT NULL,
            suggested_by TEXT NOT NULL
        )
        """
    )
    await db_conn.execute(
        """
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    await db_conn.execute(
        """
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            log_type TEXT NOT NULL,
            user_info TEXT NOT NULL,
            message TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    await db_conn.commit()


async def add_log(log_type: str, user_info: str, message: str):
    now_str = datetime.now().strftime("%d.%m %H:%M:%S")
    short_msg = message[:500]
    print(f"[{log_type.upper()}] [{now_str}] {user_info}: {short_msg}")
    if db_conn:
        await db_conn.execute(
            "INSERT INTO logs (log_type, user_info, message, created_at) VALUES (?, ?, ?, ?)",
            (log_type, user_info, short_msg, now_str),
        )
        await db_conn.commit()


async def get_logs(log_type: str):
    async with db_conn.execute(
        "SELECT id, user_info, message, created_at FROM logs WHERE log_type = ? ORDER BY id DESC",
        (log_type,),
    ) as cursor:
        return await cursor.fetchall()


async def clear_logs(log_type: str):
    await db_conn.execute("DELETE FROM logs WHERE log_type = ?", (log_type,))
    await db_conn.commit()


async def get_setting(key: str, default: str = "") -> str:
    async with db_conn.execute("SELECT value FROM settings WHERE key = ?", (key,)) as cursor:
        row = await cursor.fetchone()
        return row[0] if row else default


async def set_setting(key: str, value: str):
    await db_conn.execute(
        "INSERT INTO settings (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )
    await db_conn.commit()


async def add_book(title: str, author: str, summary: str, suggested_by: str):
    await db_conn.execute(
        "INSERT INTO books (title, author, summary, suggested_by) VALUES (?, ?, ?, ?)",
        (title, author, summary, suggested_by),
    )
    await db_conn.commit()


async def get_books():
    async with db_conn.execute(
        "SELECT id, title, author, summary, suggested_by FROM books ORDER BY id DESC"
    ) as cursor:
        return await cursor.fetchall()


async def delete_book(book_id: int):
    await db_conn.execute("DELETE FROM books WHERE id = ?", (book_id,))
    await db_conn.commit()


async def clear_books():
    await db_conn.execute("DELETE FROM books")
    await db_conn.commit()


# --- Глобальный перехватчик ошибок ---

@dp.errors()
async def global_error_handler(event: ErrorEvent):
    err_text = f"{type(event.exception).__name__}: {event.exception}"
    await add_log("error", "Bot Handler", err_text)
    return True


# --- Проверка книги через Groq (для API мини-приложения) ---

async def get_active_groq_model(user_info: str) -> str | None:
    global cached_groq_model
    if GROQ_MODEL:
        return GROQ_MODEL
    if cached_groq_model:
        return cached_groq_model

    url = "https://api.groq.com/openai/v1/models"
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}

    try:
        async with http_session.get(url, headers=headers, timeout=aiohttp.ClientTimeout(total=10)) as resp:
            if resp.status != 200:
                await add_log("error", user_info, f"Groq models HTTP {resp.status}: {await resp.text()}")
                return None
            data = await resp.json()
            models = [m["id"] for m in data.get("data", []) if "id" in m]

            skip_words = ("whisper", "tts", "guard", "playai", "orpheus", "audio", "vision")
            chat_models = [m for m in models if not any(w in m.lower() for w in skip_words)]

            for preferred in ("instant", "8b", "llama", "qwen", "gemma"):
                for m in chat_models:
                    if preferred in m.lower():
                        cached_groq_model = m
                        return cached_groq_model

            if chat_models:
                cached_groq_model = chat_models[0]
                return cached_groq_model
    except Exception as e:
        await add_log("error", user_info, f"Groq models Exception: {type(e).__name__}: {e}")

    return None


async def verify_and_summarize_book(user_text: str, user_info: str) -> dict:
    global cached_groq_model
    model_name = await get_active_groq_model(user_info)
    if not model_name:
        return {"is_book": False, "error": True}

    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    system_prompt = (
        "Ты строгий модератор заявок на аудиокниги. "
        "Определи, является ли сообщение пользователя названием реально существующей книги "
        "(допускаются опечатки, указание только названия или названия с автором). "
        "Отклоняй любой спам, приветствия, вопросы, маты, ссылки, названия фильмов и игр "
        "(если это не книга) и бессмысленный текст. "
        "Если это реальная книга, напиши краткое описание (1-2 предложения на русском, без эмодзи), "
        "о чём эта книга. "
        "Отвечай строго в формате JSON: "
        '{"is_book": true или false, "title": "Точное название", '
        '"author": "Автор или Не указан", "summary": "Краткое описание сюжета"}'
    )

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.2,
        "max_tokens": 250,
    }

    try:
        async with http_session.post(
            url, headers=headers, json=payload, timeout=aiohttp.ClientTimeout(total=15)
        ) as resp:
            resp_text = await resp.text()
            if resp.status != 200:
                if resp.status == 404:
                    cached_groq_model = None
                await add_log("error", user_info, f"Groq ({model_name}) HTTP {resp.status}: {resp_text}")
                return {"is_book": False, "error": True}
            data = json.loads(resp_text)
            raw_text = data["choices"][0]["message"]["content"]
            return json.loads(raw_text)
    except Exception as e:
        await add_log("error", user_info, f"Groq ({model_name}) Exception: {type(e).__name__}: {e}")
        return {"is_book": False, "error": True}


# --- Единственный интерфейс бота: запуск Mini App ---

def launch_webapp_kb() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Открыть мини-приложение",
                    web_app=WebAppInfo(url=WEBAPP_URL),
                )
            ]
        ]
    )


@dp.message(CommandStart())
async def cmd_start(message: Message):
    text = (
        "<b>Книги для стрима</b>\n\n"
        "Весь интерфейс переехал в мини-приложение. "
        "Нажмите на кнопку ниже, чтобы предложить книгу, связаться с создателем или открыть админку."
    )
    await message.answer(text, reply_markup=launch_webapp_kb(), parse_mode="HTML")


@dp.message()
async def any_message_to_webapp(message: Message):
    await message.answer(
        "Пожалуйста, используйте мини-приложение — нажмите на кнопку ниже.",
        reply_markup=launch_webapp_kb(),
    )


# --- Веб-сервер для Render и Mini App ---

async def health_check(request):
    return web.Response(text="Bot is alive")


async def serve_webapp(request):
    return web.FileResponse("webapp.html")


async def start_web_server():
    app = web.Application()
    app.router.add_get("/", health_check)
    app.router.add_get("/webapp", serve_webapp)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", PORT)
    await site.start()


async def main():
    global http_session
    await init_db()
    http_session = aiohttp.ClientSession()
    await start_web_server()
    await bot.delete_webhook(drop_pending_updates=True)

    # Устанавливаем кнопку запуска Mini App слева от поля ввода
    try:
        await bot.set_chat_menu_button(
            menu_button=MenuButtonWebApp(
                text="Книги",
                web_app=WebAppInfo(url=WEBAPP_URL),
            )
        )
    except TelegramBadRequest as e:
        await add_log("error", "Система", f"Не удалось задать MenuButton: {e}")

    try:
        await dp.start_polling(bot)
    finally:
        await http_session.close()
        await db_conn.close()


if __name__ == "__main__":
    asyncio.run(main())
