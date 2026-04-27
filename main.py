import asyncio
import asyncpg
import pandas as pd

from aiogram import Bot, Dispatcher, types, F
from aiogram.types import ReplyKeyboardMarkup, KeyboardButton, FSInputFile
from aiogram.filters import Command
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.fsm.state import StatesGroup, State
from aiogram.fsm.context import FSMContext

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from decouple import config

# ==== NLP ====
import pymorphy2
from nltk.stem import SnowballStemmer

morph = pymorphy2.MorphAnalyzer()
en_stemmer = SnowballStemmer("english")

def is_english(word):
    return all('a' <= c <= 'z' for c in word.lower())

def normalize_tag(tag: str) -> str:
    words = tag.lower().split()
    result = []

    for w in words:
        if is_english(w):
            result.append(en_stemmer.stem(w))
        else:
            result.append(morph.parse(w)[0].normal_form)

    return " ".join(result)

# ================= CONFIG =================
TOKEN = config('TOKEN')
ADMIN_ID = config('ADMIN_ID')

DB_CONFIG = {
    "user": config("DATABASE_USER"),
    "password": config("DATABASE_PASSWORD"),
    "database": config("DATABASE_NAME"),
    "host": config("DATABASE_HOST")
}

# ================= ML =================
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

# ================= BOT =================
bot = Bot(token=TOKEN)
dp = Dispatcher(storage=MemoryStorage())

# ================= FSM =================
class Form(StatesGroup):
    choosing_category = State()
    choosing_mode = State()
    choosing_tag_type = State()
    entering_tags = State()
    confirming_tags = State()

# ================= DB =================
async def create_tables(pool):
    async with pool.acquire() as conn:
        await conn.execute("""
        CREATE TABLE IF NOT EXISTS categories (
            id SERIAL PRIMARY KEY,
            name TEXT NOT NULL,
            code TEXT,
            parent_id INTEGER REFERENCES categories(id)
        );
        """)

        await conn.execute("""
        CREATE TABLE IF NOT EXISTS tags (
            id SERIAL PRIMARY KEY,
            user_id BIGINT,
            category_id INTEGER REFERENCES categories(id),
            tag TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """)

# ================= INIT =================
async def insert_category(conn, name, code, parent_id=None):
    return await conn.fetchval(
        "INSERT INTO categories (name, code, parent_id) VALUES ($1, $2, $3) RETURNING id",
        name, code, parent_id
    )

async def init_categories(pool):
    async with pool.acquire() as conn:
        count = await conn.fetchval("SELECT COUNT(*) FROM categories")
        if count > 0:
            return

        A = await insert_category(conn, "Производственные технологии", "A")
        A1 = await insert_category(conn, "Технологии высокой точности", "A1", A)
        A2 = await insert_category(conn, "Технологии высокой производительности", "A2", A)
        A3 = await insert_category(conn, "Новые технологические принципы и физические объекты", "A3", A)
        B = await insert_category(conn, "Промышленные технологические системы и комплексы", "B")
        B1 = await insert_category(conn, "Многофункциональное обрабатывающее и заготовительное оборудование", "B1", B)
        B2 = await insert_category(conn, "Перспективные автоматизированные технологические системы и комплексы", "B2", B)
        B3 = await insert_category(conn, "Управление технологическим оборудованием и контрольно-измерительные комплексы", "B3", B)
        C = await insert_category(conn, "Материалы и сплавы", "C")
        C1 = await insert_category(conn, "Новые конструкционные материалы", "C1", C)
        C2 = await insert_category(conn, "Высокоэффективные инструментальные материалы", "C2",
                                   C)
        C3 = await insert_category(conn,
                                   "Технологии производства новых материалов",
                                   "C3", C)

        await insert_category(conn, "Высокоточная генеральная сборка многофункционального технологического оборудования различного назначения", "A1.1", A1)
        await insert_category(conn, "Высокоточная сборка робототехнических средств для выполнения различных технологических работ производственного назначения", "A1.2", A1)
        await insert_category(conn,
                              "Высокоточная обработка базовых элементов прецизионного технологического оборудования и заготовки для их изготовления",
                              "A1.3", A1)
        await insert_category(conn,
                              "Высокоточная обработка направляющих элементов различной кинематики для прецизионного технологического оборудования",
                              "A1.4", A1)
        await insert_category(conn,
                              "Изготовление шпиндельных узлов высокой точности и их составляющих для типового и прецизионного технологического оборудования различного назначения",
                              "A1.5", A1)
        await insert_category(conn,
                              "Изготовление кинематических пар преобразования вращательного движения в поступательное высокой точности и их составляющих для типового и прецизионного технологического оборудования различного назначения",
                              "A1.6", A1)
        await insert_category(conn,
                              "Изготовление кинематических узлов высокой точности и их составляющих для типового и прецизионного технологического оборудования различного назначения",
                              "A1.7", A1)
        await insert_category(conn,
                              "Изготовление лезвийного режущего инструмента для высокоточной обработки на технологическом оборудовании различного назначения",
                              "A1.8", A1)
        await insert_category(conn,
                              "Изготовление штампового инструмента для получения деталей сложной формы и повышенной точности",
                              "A1.9", A1)
        await insert_category(conn,
                              "Высокоточная обработка заготовок из цветных, композиционных, труднообрабатываемых материалов и легких сплавов",
                              "A1.10", A1)
        await insert_category(conn,
                              "Высокоточная обработка средних и крупногабаритных заготовок сложной пространственной формы",
                              "A1.11", A1)
        await insert_category(conn,
                              "Организация процесса высокопроизводительной сборки многофункционального технологического оборудования",
                              "A2.1", A2)
        await insert_category(conn,
                              "Высокопроизводительная обработка направляющих элементов для технологического оборудования различного назначения",
                              "A2.2", A2)
        await insert_category(conn,
                              "Организация процесса высокопроизводительного изготовления и сборки кинематических пар преобразования вращательного движения в поступательное и их составляющих для технологического оборудования различного назначения",
                              "A2.3", A2)
        await insert_category(conn,
                              "Организация процесса высокопроизводительного изготовления технологической инструментальной оснастки для металлорежущего оборудования различного назначения",
                              "A2.4", A2)
        await insert_category(conn,
                              "Высокоскоростная обработка заготовок из цветных, композиционных, труднообрабатываемых материалов и легких сплавов",
                              "A2.5", A2)
        await insert_category(conn,
                              "Высокоскоростная обработка средних и крупногабаритных заготовок сложной пространственной формы",
                              "A2.6", A2)
        await insert_category(conn,
                              "Новые технологические способы и средства получения заготовок и изготовления деталей сложной пространственной формы",
                              "A3.1", A3)
        await insert_category(conn,
                              "Новые технологические способы и средства получения заготовок и изготовления деталей из труднообрабатываемых материалов",
                              "A3.2", A3)
        await insert_category(conn,
                              "Новые технологические способы и средства обеспечения геометрической точности и физико-механических свойств поверхностей деталей из различных материалов и сплавов",
                              "A3.3", A3)
        await insert_category(conn,
                              "Новые методы проектирования и конструирования изделий различного назначения, включая технологии искусственного интеллекта",
                              "A3.4", A3)
        await insert_category(conn,
                              "Новые методы и принципы технологического проектирования изготовления изделий различного назначения, включая технологии искусственного интеллекта",
                              "A3.5", A3)
        await insert_category(conn,
                              "Новые методы и принципы моделирования функций, эксплуатационной надежности и долговечности технологического оборудования, включая технологии создания «цифровых двойников»",
                              "A3.6", A3)
        await insert_category(conn,
                              "Заготовительное оборудование высокой производительности для получения заготовок из цветных, композитных и труднообрабатываемых материалов",
                              "B1.1", B1)
        await insert_category(conn,
                              "Высокоточное заготовительное оборудование для получения крупногабаритных заготовок и заготовок сложной пространственной формы",
                              "B1.2", B1)
        await insert_category(conn,
                              "Широкопрофильное многокоординатное технологическое оборудование высокой производительности",
                              "B1.3", B1)
        await insert_category(conn,
                              "Прецизионные многокоординатные обрабатывающие центры различного технологического назначения",
                              "B1.4", B1)
        await insert_category(conn,
                              "Высокоточные промышленные робототехнические системы широких технологических возможностей",
                              "B1.5", B1)
        await insert_category(conn,
                              "Высокоточные системы линейных и круговых перемещений технологического оборудования",
                              "B1.6", B1)
        await insert_category(conn,
                              "Высокоскоростные системы главного движения технологического оборудования",
                              "B1.7", B1)
        await insert_category(conn,
                              "Высокоточные кинематические пары преобразования вращательного движения в поступательное для различного технологического оборудования",
                              "B1.8", B1)
        await insert_category(conn,
                              "Высоконадежные технологические головки для эффективной обработки материалов высокой прочности",
                              "B1.9", B1)
        await insert_category(conn,
                              "Приводы движений и их компоненты высокоточного производительного технологического оборудования",
                              "B1.10", B1)
        await insert_category(conn,
                              "Роботизированные модули технологического оборудования для получения широкой номенклатуры заготовок",
                              "B2.1", B2)
        await insert_category(conn,
                              "Гибкие автоматизированные модули технологического оборудования для обработки широкой номенклатуры изделий",
                              "B2.2", B2)
        await insert_category(conn,
                              "Автоматизированные производительные транспортные, загрузочно-разгрузочные технологические робототехнические системы",
                              "B2.3", B2)
        await insert_category(conn,
                              "Автоматизированные модули технологического оборудования для обработки изделий из труднообрабатываемых материалов сложной пространственной формы",
                              "B2.4", B2)
        await insert_category(conn,
                              "Автоматизированные измерительные комплексы контроля геометрических и физико-технических характеристик изделий в процессе обработки",
                              "B2.5", B2)
        await insert_category(conn,
                              "Стандартизация и унификация компонентной базы технологического оборудования",
                              "B2.6", B2)
        await insert_category(conn,
                              "Производительные доверенные системы управления технологическим оборудованием",
                              "B3.1", B3)
        await insert_category(conn,
                              "Эффективная предиктивная диагностика технологического оборудования в производственных условиях",
                              "B3.2", B3)
        await insert_category(conn,
                              "Универсальные автоматизированные измерительные комплексы контроля точности и физико-механических свойств изготавливаемых деталей",
                              "B3.3", B3)
        await insert_category(conn,
                              "Высокопроизводительное управление производственными робототехническими системами широких технологических возможностей",
                              "B3.4", B3)
        await insert_category(conn,
                              "Высокоточные сенсорные системы оценки геометрических движений и физических характеристик автоматизированного технологического оборудования широкого назначения",
                              "B3.5", B3)
        await insert_category(conn,
                              "Материалы с повышенными эксплуатационными характеристиками для систем кинематики технологического оборудования",
                              "C1.1", C1)
        await insert_category(conn,
                              "Композитные материалы для производства компонентной базы технологического оборудования",
                              "C1.2", C1)
        await insert_category(conn,
                              "Моделирование эксплуатационных свойств конструкционных материалов ответственных компонент технологического оборудования, включая технологии создания «цифрового двойника»",
                              "C1.3", C1)
        await insert_category(conn,
                              "Высокопрочные износостойкие материалы для режущих инструментов различного назначения",
                              "C2.1", C2)
        await insert_category(conn,
                              "Высокоэффективные материалы для абразивного инструмента различного назначения",
                              "C2.2", C2)
        await insert_category(conn,
                              "Высокопрочные износостойкие материалы для штампового инструмента",
                              "C2.3", C2)
        await insert_category(conn,
                              "Моделирования износостойкости инструментальных материалов, в том числе на принципах «цифрового двойника»",
                              "C2.4", C2)
        await insert_category(conn,
                              "Высокопроизводительные процессы получения новых конструкционных материалов для компонентной базы технологического оборудования различного назначения",
                              "C3.1", C3)
        await insert_category(conn,
                              "Эффективные технологии получения композитных материалов с высокими эксплуатационными характеристиками покрытий",
                              "C3.2", C3)
        await insert_category(conn,
                              "Высокопроизводительные технологии получения инструментальных материалов",
                              "C3.3", C3)

# ================= DB HELPERS =================
async def get_root_categories(pool):
    async with pool.acquire() as conn:
        return await conn.fetch("SELECT id, name FROM categories WHERE parent_id IS NULL")

async def get_subcategories(pool, parent_id):
    async with pool.acquire() as conn:
        return await conn.fetch("SELECT id, name FROM categories WHERE parent_id = $1", parent_id)

async def get_category_by_name(pool, name):
    async with pool.acquire() as conn:
        return await conn.fetchrow(
            "SELECT id, name FROM categories WHERE name = $1",
            name
        )

async def save_tags(pool, user_id, category_id, tags_list):
    async with pool.acquire() as conn:
        for tag in tags_list:
            await conn.execute(
                "INSERT INTO tags (user_id, category_id, tag) VALUES ($1, $2, $3)",
                user_id, category_id, tag
            )

async def get_tags(pool, category_id):
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT DISTINCT tag FROM tags WHERE category_id = $1",
            category_id
        )
    return [r["tag"] for r in rows]

async def get_all_tags(pool):
    async with pool.acquire() as conn:
        rows = await conn.fetch("SELECT DISTINCT tag FROM tags")
    return [r["tag"] for r in rows]

# ================= ML =================
async def suggest_tags(pool, text, top_k=5):
    tags = await get_all_tags(pool)
    if not tags:
        return []

    tag_emb = model.encode(tags)
    text_emb = model.encode([text])

    sim = cosine_similarity(text_emb, tag_emb)[0]
    top_idx = sim.argsort()[-top_k:][::-1]

    return [tags[i] for i in top_idx]

# ================= KEYBOARDS =================
def root_kb(categories):
    return ReplyKeyboardMarkup(
        keyboard=[[KeyboardButton(text=c["name"])] for c in categories] +
                 [[KeyboardButton(text="Я админ🛠️")]],
        resize_keyboard=True
    )

def categories_kb(categories):
    return ReplyKeyboardMarkup(
        keyboard=[[KeyboardButton(text=c["name"])] for c in categories],
        resize_keyboard=True
    )

def mode_kb():
    return ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text="Вписать свои теги✍")],
            [KeyboardButton(text="Согласны ли вы с такими тегами✅️❌")],
            [KeyboardButton(text="Подобрать теги автоматически 🤖")]
        ],
        resize_keyboard=True
    )

def tag_type_kb():
    return ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text="Односложные теги")],
            [KeyboardButton(text="Теги-словосочетания")]
        ],
        resize_keyboard=True
    )

def yes_no_kb():
    return ReplyKeyboardMarkup(
        keyboard=[[KeyboardButton(text="Да"), KeyboardButton(text="Нет")]],
        resize_keyboard=True
    )

# ================= START =================
@dp.message(Command("start"))
async def start(message: types.Message, state: FSMContext):
    pool = dp["db"]
    cats = await get_root_categories(pool)

    await state.set_state(Form.choosing_category)
    await message.answer("Здравствуйте, я сборщик тэгов, но в узких кругах меня называют Коллектор. По жизни я занимаюсь сбором тегов по научным направлениям. Выберите направление научного направления, с какими тегами вы хотели бы поработать:", reply_markup=root_kb(cats))

# ================= CATEGORY =================
@dp.message(Form.choosing_category)
async def choose_category(message: types.Message, state: FSMContext):
    pool = dp["db"]

    if message.text == "Я админ🛠️":
        if message.from_user.id != ADMIN_ID:
            await message.answer("Врёшь")
            return
        file = await export_csv(pool)
        await message.answer_document(FSInputFile(file))
        return

    selected = await get_category_by_name(pool, message.text)

    if not selected:
        await message.answer("Я довольно прогматичен, пока слишком занят общаться на сторонние темы. Лучше выберите что-нибудь из представленного выбора")
        return

    subcats = await get_subcategories(pool, selected["id"])

    if subcats:
        await message.answer("Подкатегория:", reply_markup=categories_kb(subcats))
    else:
        await state.update_data(category_id=selected["id"])
        await state.set_state(Form.choosing_mode)
        await message.answer("Режим:", reply_markup=mode_kb())

# ================= MODE =================
@dp.message(Form.choosing_mode, F.text == "Вписать свои теги✍")
async def manual_mode(message: types.Message, state: FSMContext):
    await state.set_state(Form.choosing_tag_type)
    await message.answer("Тип тегов:", reply_markup=tag_type_kb())

@dp.message(Form.choosing_tag_type)
async def choose_tag_type(message: types.Message, state: FSMContext):
    if message.text == "Односложные теги":
        await state.update_data(tag_type="single")
    else:
        await state.update_data(tag_type="phrase")

    await state.set_state(Form.entering_tags)
    await message.answer("Введите теги через запятую:")

@dp.message(Form.choosing_mode, F.text == "Согласны ли вы с такими тегами✅️❌")
async def check_mode(message: types.Message, state: FSMContext):
    pool = dp["db"]
    data = await state.get_data()

    tags = await get_tags(pool, data["category_id"])

    if not tags:
        await message.answer("Нет тегов, введите свои")
        await state.set_state(Form.choosing_tag_type)
        await message.answer("Тип тегов:", reply_markup=tag_type_kb())
        return

    await state.update_data(suggested_tags=tags)

    await message.answer(
        f"{', '.join(tags)}\n\nСогласны?",
        reply_markup=yes_no_kb()
    )
    await state.set_state(Form.confirming_tags)

@dp.message(Form.choosing_mode, F.text == "Подобрать теги автоматически 🤖")
async def auto_mode(message: types.Message, state: FSMContext):
    await state.update_data(auto_mode=True)
    await state.set_state(Form.entering_tags)
    await message.answer("Введите текст для анализа:")


# ================= ENTER =================
@dp.message(Form.entering_tags)
async def enter_tags(message: types.Message, state: FSMContext):
    pool = dp["db"]
    data = await state.get_data()

    # ==== 🤖 AUTO MODE ====
    if data.get("auto_mode"):
        tags = await suggest_tags(pool, message.text)

        if not tags:
            await message.answer("Нет базы тегов")
            return

        await state.update_data(suggested_tags=tags)

        await message.answer(
            f"🤖 {', '.join(tags)}\n\nСогласны?",
            reply_markup=yes_no_kb()
        )
        await state.set_state(Form.confirming_tags)
        return

    # ==== ✍️ MANUAL MODE ====
    raw_tags = [t.strip().lower() for t in message.text.split(",") if t.strip()]

    if data.get("tag_type") == "single":
        processed = [normalize_tag(t) for t in raw_tags]
    else:
        processed = raw_tags

    unique_tags = list(set(processed))

    await state.update_data(user_tags=unique_tags)

    await message.answer(
        f"{', '.join(unique_tags)}\n\nПодтвердить?",
        reply_markup=yes_no_kb()
    )
    await state.set_state(Form.confirming_tags)

# ================= CONFIRM =================
@dp.message(Form.confirming_tags, F.text == "Да")
async def confirm_yes(message: types.Message, state: FSMContext):
    pool = dp["db"]
    data = await state.get_data()

    if "user_tags" in data:
        await save_tags(pool, message.from_user.id, data["category_id"], data["user_tags"])
        await message.answer("Сохранено ✅")

    cats = await get_root_categories(pool)
    await state.set_state(Form.choosing_category)
    await message.answer("Сначала:", reply_markup=root_kb(cats))

@dp.message(Form.confirming_tags, F.text == "Нет")
async def confirm_no(message: types.Message, state: FSMContext):
    await state.set_state(Form.choosing_mode)
    await message.answer("Попробуем снова", reply_markup=mode_kb())

# ================= EXPORT =================
async def export_csv(pool):
    async with pool.acquire() as conn:
        rows = await conn.fetch("SELECT * FROM tags")

    df = pd.DataFrame(rows)
    file = "export.csv"
    df.to_csv(file, index=False)
    return file

# ================= MAIN =================
async def main():
    pool = await asyncpg.create_pool(**DB_CONFIG)

    await create_tables(pool)
    await init_categories(pool)

    dp["db"] = pool

    print("Bot started")
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())