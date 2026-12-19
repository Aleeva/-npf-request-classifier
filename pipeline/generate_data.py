
import random
from pathlib import Path

import pandas as pd


# Настройки генерации
SEED = 42
TRAIN_PER_CLASS = 400
VAL_PER_CLASS = 80
DATA_VERSION = "1.0"

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

rng = random.Random(SEED)


# Шаблоны обращений по категориям
TEMPLATES = {
    "ops": {
        "train": [
            "Хочу узнать сумму пенсионных накоплений",
            "Как проверить состояние накопительной пенсии",
            "Где посмотреть доходность моих накоплений",
            "Как перевести пенсионные накопления в другой фонд",
            "Когда отразится инвестиционный доход по ОПС",
            "Как получить выписку по пенсионному счету",
            "Почему не отображаются пенсионные накопления",
            "Как узнать текущего страховщика по ОПС",
        ],
        "validation": [
            "Какая сумма находится на моем накопительном счете",
            "Можно ли узнать результаты инвестирования пенсионных средств",
            "В каком фонде сейчас находятся мои накопления",
        ],
    },
    "pds": {
        "train": [
            "Как заключить договор долгосрочных сбережений",
            "Когда поступит государственное софинансирование",
            "Как пополнить счет по программе ПДС",
            "Какой минимальный взнос по договору ПДС",
            "Как перевести накопления в долгосрочные сбережения",
            "Как получить налоговый вычет по ПДС",
            "Как проверить сумму взносов по ПДС",
            "Какие условия участия в программе сбережений",
        ],
        "validation": [
            "Сколько государство добавит к моим сбережениям",
            "Можно ли стать участником программы долгосрочных сбережений",
            "Предусмотрены ли налоговые льготы для участников ПДС",
        ],
    },
    "payments": {
        "train": [
            "Как оформить пенсионную выплату",
            "Когда поступит назначенная пенсия",
            "Какие документы нужны для получения выплаты",
            "Почему задерживается пенсионная выплата",
            "Как получить единовременную выплату",
            "Как узнать размер назначенной пенсии",
            "Как оформить срочную пенсионную выплату",
            "Когда начнут перечислять пенсионные выплаты",
        ],
        "validation": [
            "На какую дату запланировано перечисление пенсии",
            "Что необходимо предоставить для назначения выплаты",
            "Можно ли получить пенсионные средства единовременно",
        ],
    },
    "termination": {
        "train": [
            "Как расторгнуть договор с фондом",
            "Хочу закрыть действующий договор",
            "Как получить выкупную сумму",
            "Какие документы нужны для расторжения договора",
            "Когда вернут деньги после закрытия договора",
            "Как подать заявление на прекращение договора",
            "Какие потери будут при досрочном расторжении",
            "Можно ли отказаться от действующего договора",
        ],
        "validation": [
            "Хочу прекратить действие соглашения с фондом",
            "Как рассчитывается сумма при досрочном выходе",
            "В какой срок возвращаются средства при расторжении",
        ],
    },
    "personal_data": {
        "train": [
            "Как изменить фамилию в личном кабинете",
            "Хочу обновить паспортные данные",
            "Как поменять номер телефона",
            "Как изменить адрес регистрации",
            "Как обновить электронную почту",
            "Как сообщить фонду о смене паспорта",
            "Как исправить ошибку в персональных данных",
            "Как изменить банковские реквизиты",
        ],
        "validation": [
            "Получила новый паспорт куда передать сведения",
            "Необходимо актуализировать контактную информацию",
            "В личном кабинете указана старая фамилия",
        ],
    },
}


# Дополнительные элементы обращений
PREFIXES = [
    "",
    "Здравствуйте!",
    "Добрый день!",
    "Добрый вечер!",
    "Подскажите, пожалуйста,",
    "Будьте добры, уточните,",
    "Хотелось бы узнать,",
    "Прошу сообщить,",
]

SUFFIXES = [
    "",
    "Заранее спасибо.",
    "Буду благодарен за ответ.",
    "Прошу предоставить информацию.",
    "Не нашел информацию в личном кабинете.",
    "Можно уточнить подробнее?",
    "Жду вашего ответа.",
    "Обращаюсь впервые.",
]


def add_noise(text):
    """Добавляет вариативность оформления текста."""

    mode = rng.choice([
        "original",
        "lowercase",
        "no_punctuation",
        "uppercase",
        "typo",
    ])

    if mode == "lowercase":
        return text.lower()

    if mode == "uppercase":
        return text.upper()

    if mode == "no_punctuation":
        return text.translate(
            str.maketrans("", "", ".,!?")
        )

    if mode == "typo":
        positions = [
            i for i in range(len(text) - 1)
            if text[i].isalpha()
            and text[i + 1].isalpha()
            and text[i] != text[i + 1]
        ]

        if positions:
            i = rng.choice(positions)
            chars = list(text)
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
            return "".join(chars)

    return text


def generate_text(template):
    """Формирует одно синтетическое обращение."""

    prefix = rng.choice(PREFIXES)
    suffix = rng.choice(SUFFIXES)

    text = " ".join(
        part for part in [prefix, template, suffix]
        if part
    )

    return add_noise(text)


def generate_dataset(split, samples_per_class):
    """Создает сбалансированный набор данных."""

    records = []
    used_texts = set()

    for label, templates in TEMPLATES.items():
        generated = 0

        while generated < samples_per_class:
            template = rng.choice(templates[split])
            text = generate_text(template)

            # Исключаем точные дубликаты
            normalized = text.lower().strip()

            if normalized in used_texts:
                continue

            used_texts.add(normalized)

            records.append({
                "text": text,
                "label": label,
                "split": split,
                "data_version": DATA_VERSION,
            })

            generated += 1

    df = pd.DataFrame(records)

    # Воспроизводимое перемешивание
    df = df.sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)

    df.insert(
        0,
        "id",
        [
            f"{split}_{i:04d}"
            for i in range(1, len(df) + 1)
        ]
    )

    return df


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    train = generate_dataset(
        "train",
        TRAIN_PER_CLASS
    )

    validation = generate_dataset(
        "validation",
        VAL_PER_CLASS
    )

    # Проверяем отсутствие точных пересечений
    overlap = set(
        train["text"].str.lower().str.strip()
    ) & set(
        validation["text"].str.lower().str.strip()
    )

    assert not overlap, "Обнаружена утечка данных"

    train.to_csv(
        DATA_DIR / "train.csv",
        index=False,
        encoding="utf-8-sig"
    )

    validation.to_csv(
        DATA_DIR / "validation.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("Data generation completed")
    print(f"Seed: {SEED}")
    print(f"Data version: {DATA_VERSION}")

    print("\nTrain shape:", train.shape)
    print(train["label"].value_counts())

    print("\nValidation shape:", validation.shape)
    print(validation["label"].value_counts())

    print("\nDataset overlap:", len(overlap))


if __name__ == "__main__":
    main()

