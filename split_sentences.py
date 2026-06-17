import spacy
import sys
from pathlib import Path

# Загружаем модель spaCy
nlp = spacy.load("ru_core_news_md")


def split_into_sentences(text: str):
    """Разбивает текст на предложения."""
    doc = nlp(text)
    sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
    return sentences


def main():
    if len(sys.argv) < 2:
        print("Ошибка: Не указан входной файл.")
        print("Использование: python split_sentences.py <input_file> [output_file]")
        sys.exit(1)

    input_path = sys.argv[1]
    
    if len(sys.argv) > 2:
        output_path = sys.argv[2]
    else:
        output_path = str(Path(input_path).with_name("sentences.txt"))

    try:
        with open(input_path, "r", encoding="utf-8") as f:
            text = f.read()

        sentences = split_into_sentences(text)

        with open(output_path, "w", encoding="utf-8") as f:
            for sentence in sentences:
                f.write(sentence + "\n")

        print(f"Разбиение завершено. Сохранено {len(sentences)} предложений.")
        print(f"Файл сохранен: {output_path}")

    except Exception as e:
        print(f"Ошибка при разбиении текста: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()