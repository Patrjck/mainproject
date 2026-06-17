# Генератор тестов из текста

Автоматическая генерация тестовых вопросов с правильными ответами и дистракторами из учебных текстов на русском языке.

## Описание

Проект реализует пайплайн обработки текста и генерации тестов, состоящий из следующих этапов:

1. **Очистка текста** — удаление HTML-тегов, мусорных символов, нормализация пробелов и пунктуации.
2. **Разбиение на предложения** — сегментация текста на предложения с помощью модели spaCy (`ru_core_news_md`).
3. **Ранжирование предложений** — определение наиболее важных предложений на основе эмбеддингов (`multilingual-e5-base`), кластеризации (KMeans) и комбинированного скоринга (близость к центроиду + центральность + позиция).
4. **Генерация вопросов и ответов** — fine-tuned модель RuT5 для формирования вопросов и ответов по ключевым предложениям.
5. **Генерация дистракторов** — использование Groq API (Llama 3.3 70B) для создания правдоподобных неверных вариантов ответов.

## Структура проекта

```
├── program.py                         # GUI (tkinter) — главный файл запуска
├── clean_text.py                      # Очистка текста
├── split_sentences.py                 # Разбиение на предложения (spaCy)
├── importance.py                      # Ранжирование предложений по важности
├── model_rut5_multitask_finetuned.py  # Генерация вопросов/ответов (RuT5)
├── generate_distractors.py            # Генерация дистракторов (Groq API)
├── e5-base/                           # Модель sentence-transformers (не в репозитории)
├── rut5-finetuned/                    # Fine-tuned модель RuT5 (не в репозитории)
├── requirements.txt
└── README.md
```

## Установка

### 1. Клонирование репозитория

```bash
git clone https://github.com/Patrjck/mainproject.git
cd mainproject
```

### 2. Создание виртуального окружения

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/macOS
```

### 3. Установка зависимостей

```bash
pip install -r requirements.txt
```

### 4. Скачивание моделей

Модели не включены в репозиторий из-за большого размера. Необходимо скачать их отдельно:

- **e5-base** — `intfloat/multilingual-e5-base` (sentence-transformers)
- **rut5-finetuned** — дообученная модель RuT5 для генерации вопросов

Поместите модели в корень проекта в папки `e5-base/` и `rut5-finetuned/` соответственно.

### 5. Установка модели spaCy

```bash
python -m spacy download ru_core_news_md
```

### 6. переменная окружения

Для генерации дистракторов необходим API-ключ Groq:

```bash
set GROQ_API_KEY=your_api_key        # Windows
# export GROQ_API_KEY=your_api_key   # Linux/macOS
```

## Запуск

```bash
python program.py
```

Откроется графическое окно, где можно:
- Выбрать текстовый файл (.txt)
- Задать количество простых вопросов (N)
- Задать количество вопросов с дистракторами (M)
- Запустить генерацию

## Зависимости

- Python 3.10+
- PyTorch
- Transformers (Hugging Face)
- Sentence-Transformers
- scikit-learn
- NumPy
- spaCy
- Groq (API для генерации дистракторов)
- tkinter (входит в стандартную поставку Python)
