import re
from pathlib import Path

def clean_text(text: str) -> str:
    """
    Очистка текста для последующей обработки NLP.
    Убирает HTML, контрольные символы, мусор, нормализует пробелы и пунктуацию.
    """
    # Удаляем HTML теги
    text = re.sub(r"<[^>]+>", " ", text)
    
    # Удаляем невидимые/контрольные символы
    text = re.sub(r"[\x00-\x1F\x7F]", " ", text)
    
    # Удаляем редкие мусорные unicode символы, сохраняя буквы и базовую пунктуацию
    text = re.sub(r"[^\w\s.,!?%:;()\-—–\"'«»°/+=€$₽]", " ", text)
    
    # Нормализуем тире
    text = re.sub(r"[–—]", "-", text)
    
    # Убираем повторяющиеся знаки препинания
    text = re.sub(r"([.,!?]){2,}", r"\1", text)
    
    # Убираем слишком длинные повторы символов
    text = re.sub(r"(.)\1{4,}", r"\1", text)
    
    # Нормализуем пробелы
    text = re.sub(r"\s+", " ", text)
    
    return text.strip()


def clean_text_file(input_path: str, output_path: str = None) -> str:
    """Очищает текст из файла и сохраняет результат (или возвращает строку)."""
    if output_path is None:
        output_path = str(Path(input_path).with_name("clean_text.txt"))
    
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()
    
    cleaned = clean_text(text)
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(cleaned)
    
    return cleaned