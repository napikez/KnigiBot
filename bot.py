import asyncio
import html
import json
import os
import time
from datetime import datetime
import aiohttp
import aiosqlite
from aiohttp import web
from aiogram import Bot, Dispatcher, F
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import CallbackQuery, ErrorEvent, InlineKeyboardButton, InlineKeyboardMarkup, Message

BOT_TOKEN = os.getenv("BOT_TOKEN")
ADMIN_ID = int(os.getenv("ADMIN_ID", "0"))
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "")
PORT = int(os.getenv("PORT", "10000"))
DB_PATH = "books.db"

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher(storage=MemoryStorage())

db_conn: aiosqlite.Connection | None = None
http_session: aiohttp.ClientSession | None = None
cached_groq_model: str | None = None

user_cooldowns: dict[int, float] = {}
COOLDOWN_SECONDS = 30
BOOKS_PER_PAGE = 5
LOGS_PER_PAGE = 8


class BotStates(StatesGroup):
    waiting_for_book = State()
    confirming_book = State()
    waiting_for_creator_contact = State()


# --- Вспомогательные функции ---

def format_user(user) -> str:
    if not user:
        return "Система"
    uname = f"@{user.username}" if user.username else "без юзернейма"
    return f"{uname} (ID: {user.id})"


async def safe_edit(callback: CallbackQuery, text: str, reply_markup: InlineKeyboardMarkup):
    try:
        await callback.message.edit_text(text, reply_markup=reply_markup, parse_mode="HTML")
    except TelegramBadRequest as e:
        if "message is not modified" not in str(e).lower():
            await callback.message.answer(text, reply_markup=reply_markup, parse_mode="HTML")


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


# --- Глобальный перехватчик ошибок бота ---

@dp.errors()
async def global_error_handler(event: ErrorEvent):
    err_text = f"{type(event.exception).__name__}: {event.exception}"
    await add_log("error", "Bot Handler", err_text)
    return True


# --- Автоподбор модели и проверка книги через Groq ---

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


# --- Клавиатуры ---

def main_menu_kb(is_admin: bool) -> InlineKeyboardMarkup:
    buttons = [
        [InlineKeyboardButton(text="Предложить книгу", callback_data="suggest_book")],
        [InlineKeyboardButton(text="Личка создателя", callback_data="creator_contact")],
    ]
    if is_admin:
        buttons.append([InlineKeyboardButton(text="Админ-панель", callback_data="admin_panel")])
    return InlineKeyboardMarkup(inline_keyboard=buttons)


def back_to_main_kb() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[[InlineKeyboardButton(text="Назад", callback_data="main_menu")]]
    )


def confirm_book_kb() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="Да", callback_data="confirm_book_yes"),
                InlineKeyboardButton(text="Нет", callback_data="confirm_book_no"),
            ]
        ]
    )


def admin_panel_kb() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="Список книг", callback_data="admin_books:0")],
            [
                InlineKeyboardButton(text="Логи книг", callback_data="admin_logs:action:0"),
                InlineKeyboardButton(text="Логи ошибок", callback_data="admin_logs:error:0"),
            ],
            [InlineKeyboardButton(text="Настроить личку создателя", callback_data="admin_set_contact")],
            [InlineKeyboardButton(text="Назад", callback_data="main_menu")],
        ]
    )


# --- Пользовательские хендлеры ---

@dp.message(CommandStart())
async def cmd_start(message: Message, state: FSMContext):
    await state.clear()
    is_admin = message.from_user.id == ADMIN_ID
    text = (
        "<b>Главное меню</b>\n\n"
        "Здесь можно предложить книгу для стрима или связаться с создателем."
    )
    await message.answer(text, reply_markup=main_menu_kb(is_admin), parse_mode="HTML")


@dp.callback_query(F.data == "main_menu")
async def cb_main_menu(callback: CallbackQuery, state: FSMContext):
    await callback.answer()
    await state.clear()
    is_admin = callback.from_user.id == ADMIN_ID
    text = (
        "<b>Главное меню</b>\n\n"
        "Здесь можно предложить книгу для стрима или связаться с создателем."
    )
    await safe_edit(callback, text, main_menu_kb(is_admin))


@dp.callback_query(F.data == "suggest_book")
async def cb_suggest_book(callback: CallbackQuery, state: FSMContext):
    await callback.answer()
    await state.set_state(BotStates.waiting_for_book)
    text = (
        "<b>Предложить книгу</b>\n\n"
        "Напишите в чат название книги (желательно с автором).\n"
        "Бот принимает только реально существующие книги — спам и посторонние сообщения "
        "автоматически отклоняются."
    )
    await safe_edit(callback, text, back_to_main_kb())


@dp.callback_query(F.data == "creator_contact")
async def cb_creator_contact(callback: CallbackQuery):
    await callback.answer()
    contact = html.escape(await get_setting("creator_contact", "Контакт пока не указан."))
    text = f"<b>Личка админа</b>\n\n{contact}"
    await safe_edit(callback, text, back_to_main_kb())


@dp.message(BotStates.waiting_for_book, F.text)
async def process_book_suggestion(message: Message, state: FSMContext):
    user_id = message.from_user.id
    user_info = format_user(message.from_user)
    text = message.text.strip()

    if len(text) < 2 or len(text) > 150:
        await message.answer("Напишите коротко: только название книги и автора.")
        return

    now = time.time()
    if now - user_cooldowns.get(user_id, 0) < COOLDOWN_SECONDS:
        await message.answer("Подождите немного перед отправкой следующей книги.")
        return

    user_cooldowns[user_id] = now
    status_msg = await message.answer("Проверяю книгу...")

    result = await verify_and_summarize_book(text, user_info)

    if result.get("error"):
        await add_log("action", user_info, f"Запрос: «{text}» | Итог: ошибка API")
        await status_msg.edit_text("Ошибка проверки. Попробуйте ещё раз через минуту.")
        return

    if not result.get("is_book"):
        await add_log("action", user_info, f"Запрос: «{text}» | Итог: отклонено ИИ (не книга)")
        await status_msg.edit_text(
            "Это не похоже на книгу. Напишите только название существующей книги (можно с автором)."
        )
        return

    title = result.get("title", text)
    author = result.get("author", "Не указан")
    summary = result.get("summary", "Описание отсутствует.")

    await add_log("action", user_info, f"Запрос: «{text}» | Найдено: {title} — {author} (ожидает подтверждения)")

    await state.update_data(
        book_title=title,
        book_author=author,
        book_summary=summary,
        book_suggested_by=user_info,
    )
    await state.set_state(BotStates.confirming_book)

    await status_msg.edit_text(
        f"<b>Вы имели в виду эту книгу?</b>\n\n"
        f"<b>Название:</b> {html.escape(title)}\n"
        f"<b>Автор:</b> {html.escape(author)}\n"
        f"<b>О чём:</b> {html.escape(summary)}",
        reply_markup=confirm_book_kb(),
        parse_mode="HTML",
    )


@dp.callback_query(BotStates.confirming_book, F.data == "confirm_book_yes")
async def cb_confirm_book_yes(callback: CallbackQuery, state: FSMContext):
    await callback.answer()
    data = await state.get_data()

    title = data.get("book_title")
    author = data.get("book_author")
    summary = data.get("book_summary")
    suggested_by = data.get("book_suggested_by")

    if not title:
        await state.clear()
        is_admin = callback.from_user.id == ADMIN_ID
        await safe_edit(callback, "Данные устарели. Попробуйте предложить книгу заново.", main_menu_kb(is_admin))
        return

    await add_book(title, author, summary, suggested_by)
    await add_log("action", format_user(callback.from_user), f"Подтвердил добавление: {title} — {author}")
    await state.clear()

    is_admin = callback.from_user.id == ADMIN_ID
    await safe_edit(
        callback,
        f"<b>Книга добавлена в список</b>\n\n"
        f"<b>Название:</b> {html.escape(title)}\n"
        f"<b>Автор:</b> {html.escape(author)}",
        main_menu_kb(is_admin),
    )


@dp.callback_query(BotStates.confirming_book, F.data == "confirm_book_no")
async def cb_confirm_book_no(callback: CallbackQuery, state: FSMContext):
    await callback.answer()
    data = await state.get_data()
    title = data.get("book_title", "неизвестно")
    await add_log("action", format_user(callback.from_user), f"Отменил выбор (нажал Нет): {title}")

    await state.set_state(BotStates.waiting_for_book)
    user_cooldowns.pop(callback.from_user.id, None)
    await safe_edit(
        callback,
        "<b>Уточните книгу</b>\n\n"
        "Напишите в чат точное название книги и автора.",
        back_to_main_kb(),
    )


@dp.message(BotStates.waiting_for_book)
async def reject_non_text_book(message: Message):
    await message.answer("Принимается только текст с названием книги.")


# --- Админ-панель ---

@dp.callback_query(F.data == "admin_panel")
async def cb_admin_panel(callback: CallbackQuery, state: FSMContext):
    if callback.from_user.id != ADMIN_ID:
        await callback.answer("Нет доступа.", show_alert=True)
        return

    await callback.answer()
    await state.clear()
    books = await get_books()
    err_logs = await get_logs("error")
    act_logs = await get_logs("action")
    contact = html.escape(await get_setting("creator_contact", "Не указан"))
    text = (
        "<b>Админ-панель</b>\n\n"
        f"Книг в списке: {len(books)}\n"
        f"Записей в логах книг: {len(act_logs)}\n"
        f"Записей в логах ошибок: {len(err_logs)}\n"
        f"Текущая личка создателя: {contact}"
    )
    await safe_edit(callback, text, admin_panel_kb())


async def render_admin_books(callback: CallbackQuery, page: int):
    books = await get_books()

    if not books:
        await safe_edit(
            callback,
            "<b>Список книг</b>\n\nСписок пока пуст.",
            InlineKeyboardMarkup(
                inline_keyboard=[[InlineKeyboardButton(text="Назад", callback_data="admin_panel")]]
            ),
        )
        return

    total_pages = (len(books) - 1) // BOOKS_PER_PAGE + 1
    page = max(0, min(page, total_pages - 1))
    chunk = books[page * BOOKS_PER_PAGE : (page + 1) * BOOKS_PER_PAGE]

    lines = [f"<b>Список книг (стр. {page + 1}/{total_pages})</b>\n"]
    kb_rows = []

    for book_id, title, author, summary, suggested_by in chunk:
        lines.append(
            f"<b>#{book_id}. {html.escape(title)}</b> — {html.escape(author)}\n"
            f"О чём: {html.escape(summary)}\n"
            f"От: {html.escape(suggested_by)}\n"
        )
        kb_rows.append(
            [InlineKeyboardButton(text=f"Удалить #{book_id}", callback_data=f"del_book:{book_id}:{page}")]
        )

    nav_row = []
    if page > 0:
        nav_row.append(InlineKeyboardButton(text="Предыдущая", callback_data=f"admin_books:{page - 1}"))
    if page < total_pages - 1:
        nav_row.append(InlineKeyboardButton(text="Следующая", callback_data=f"admin_books:{page + 1}"))
    if nav_row:
        kb_rows.append(nav_row)

    kb_rows.append([InlineKeyboardButton(text="Очистить весь список", callback_data="admin_clear_books")])
    kb_rows.append([InlineKeyboardButton(text="Назад", callback_data="admin_panel")])

    await safe_edit(callback, "\n".join(lines), InlineKeyboardMarkup(inline_keyboard=kb_rows))


async def render_admin_logs(callback: CallbackQuery, log_type: str, page: int):
    logs = await get_logs(log_type)
    header = "Логи ошибок" if log_type == "error" else "Логи книг"

    if not logs:
        await safe_edit(
            callback,
            f"<b>{header}</b>\n\nЗаписей пока нет.",
            InlineKeyboardMarkup(
                inline_keyboard=[[InlineKeyboardButton(text="Назад", callback_data="admin_panel")]]
            ),
        )
        return

    total_pages = (len(logs) - 1) // LOGS_PER_PAGE + 1
    page = max(0, min(page, total_pages - 1))
    chunk = logs[page * LOGS_PER_PAGE : (page + 1) * LOGS_PER_PAGE]

    lines = [f"<b>{header} (стр. {page + 1}/{total_pages})</b>\n"]
    for log_id, user_info, msg, created_at in chunk:
        lines.append(
            f"<b>[{html.escape(created_at)}] {html.escape(user_info)}</b>\n"
            f"{html.escape(msg)}\n"
        )

    kb_rows = []
    nav_row = []
    if page > 0:
        nav_row.append(InlineKeyboardButton(text="Предыдущая", callback_data=f"admin_logs:{log_type}:{page - 1}"))
    if page < total_pages - 1:
        nav_row.append(InlineKeyboardButton(text="Следующая", callback_data=f"admin_logs:{log_type}:{page + 1}"))
    if nav_row:
        kb_rows.append(nav_row)

    kb_rows.append([InlineKeyboardButton(text="Очистить эти логи", callback_data=f"clear_logs:{log_type}")])
    kb_rows.append([InlineKeyboardButton(text="Назад", callback_data="admin_panel")])

    full_text = "\n".join(lines)
    if len(full_text) > 4000:
        full_text = full_text[:3990] + "\n..."

    await safe_edit(callback, full_text, InlineKeyboardMarkup(inline_keyboard=kb_rows))


@dp.callback_query(F.data.startswith("admin_books:"))
async def cb_admin_books(callback: CallbackQuery):
    if callback.from_user.id != ADMIN_ID:
        await callback.answer("Нет доступа.", show_alert=True)
        return

    await callback.answer()
    page = int(callback.data.split(":")[1])
    await render_admin_books(callback, page)


@dp.callback_query(F.data.startswith("del_book:"))
async def cb_delete_book(callback: CallbackQuery):
    if callback.from_user.id != ADMIN_ID:
        await callback.answer("Нет доступа.", show_alert=True)
        return

    await callback.answer("Удалено")
    _, book_id_str, page_str = callback.data.split(":")
    await delete_book(int(book_id_str))
    await render_admin_books(callback, int(page_str))


@dp.callback_query(F.data == "admin_clear_books")
async def cb_clear_books(callback: CallbackQuery):
    if callback.from_user.id != ADMIN_ID:
        await callback.answer("Нет доступа.", show_alert=True)
        return

    await callback.answer("Список очищен")
    await clear_books()
    await render_admin_books(callback, 0)


@dp.callback_query(F.data.startswith("admin_logs:"))
async def cb_admin_logs(callback: CallbackQuery):
    if callback.from_user.id != ADMIN_ID:
        await callback.answer("Нет доступа.", show_alert=True)
        return

    await callback.answer()
    _, log_type, page_str = callback.data.split(":")
    await render_admin_logs(callback, log_type, int(page_str))


@dp.callback_query(F.data.startswith("clear_logs:"))
async def cb_clear_logs(callback: CallbackQuery):
    if callback.from_user.id != ADMIN_ID:
        await callback.answer("Нет доступа.", show_alert=True)
        return

    await callback.answer("Логи очищены")
    log_type = callback.data.split(":")[1]
    await clear_logs(log_type)
    await render_admin_logs(callback, log_type, 0)


@dp.callback_query(F.data == "admin_set_contact")
async def cb_admin_set_contact(callback: CallbackQuery, state: FSMContext):
    if callback.from_user.id != ADMIN_ID:
        await callback.answer("Нет доступа.", show_alert=True)
        return

    await callback.answer()
    await state.set_state(BotStates.waiting_for_creator_contact)
    current = html.escape(await get_setting("creator_contact", "Не указан"))
    text = (
        "<b>Настройка лички создателя</b>\n\n"
        f"Текущее значение: {current}\n\n"
        "Отправьте новый юзернейм (например, @username) или ссылку."
    )
    await safe_edit(
        callback,
        text,
        InlineKeyboardMarkup(
            inline_keyboard=[[InlineKeyboardButton(text="Отмена", callback_data="admin_panel")]]
        ),
    )


@dp.message(BotStates.waiting_for_creator_contact, F.text)
async def process_creator_contact(message: Message, state: FSMContext):
    if message.from_user.id != ADMIN_ID:
        return

    new_contact = message.text.strip()
    await set_setting("creator_contact", new_contact)
    await state.clear()

    await message.answer(
        f"Личка создателя обновлена: {new_contact}",
        reply_markup=admin_panel_kb(),
    )


# --- Веб-сервер для Render ---

async def health_check(request):
    return web.Response(text="Bot is alive")


async def start_web_server():
    app = web.Application()
    app.router.add_get("/", health_check)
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
    try:
        await dp.start_polling(bot)
    finally:
        await http_session.close()
        await db_conn.close()


if __name__ == "__main__":
    asyncio.run(main())
