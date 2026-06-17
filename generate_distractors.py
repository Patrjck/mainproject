import os
import numpy as np
from groq import Groq
from pathlib import Path
from typing import List, Dict

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

def generate_distractors(
    sentence: str, 
    question: str, 
    correct_answer: str, 
    num: int = 3
) -> List[str]:
    """
    Генерируем правдоподобные дистракторы с помощью Groq.
    Возвращает список из num дистракторов.
    """
    if not os.environ.get("GROQ_API_KEY"):
        raise EnvironmentError("Не установлена переменная окружения GROQ_API_KEY")

    system_prompt = """Ты — педагог, составляющий тесты. 
Твоя задача — генерировать правдоподобные, но неверные варианты ответов (дистракторы) для вопроса с одним правильным ответом.

Правила создания дистракторов:
1. Они должны быть похожи по стилю и длине на правильный ответ.
2. Используй близкие по смыслу понятия, распространённые ошибки студентов или частично верную информацию.
3. Дистракторы должны звучать убедительно, избегай очевидной бессмыслицы.
4. Не повторяй правильный ответ и не используй его ключевые слова напрямую.

Ответь строго в формате:
Дистрактор 1: [текст]
Дистрактор 2: [текст]
Дистрактор 3: [текст]

Контекст (предложение из учебника): {sentence}"""

    user_prompt = f"""Вопрос: {question}
Правильный ответ: {correct_answer}

Сгенерируй ровно {num} правдоподобных дистрактора."""

    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt.format(sentence=sentence)},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.7,
            max_tokens=400,
            top_p=0.9,
        )
        response = completion.choices[0].message.content.strip()
        
        # Парсим ответ в список дистракторов
        distractors = []
        for line in response.split('\n'):
            line = line.strip()
            if line.startswith("Дистрактор") and ":" in line:
                distractor = line.split(":", 1)[1].strip()
                if distractor:
                    distractors.append(distractor)
        
        # Если не удалось распарсить — возвращаем как есть
        if len(distractors) < num:
            distractors = [line.strip() for line in response.split('\n') if line.strip()][:num]
            
        return distractors[:num]
    
    except Exception as e:
        return [f"Ошибка генерации дистрактора: {str(e)}"] * num


def save_stochastic_with_distractors(
    importance_path: str, 
    output_path: str, 
    num: int, 
    t5_generator
) -> None:
    """Выбирает M предложений по весам, создает Q&A через T5 и дистракторы через Groq."""
    
    # 1. Загружаем данные из файла важности
    sentences, weights = [], []
    with open(importance_path, "r", encoding="utf-8") as f:
        for line in f:
            if "|" not in line: continue
            parts = line.split("|", 1)
            weight = float(parts[0].strip().split()[-1])
            sentence = parts[1].strip()
            sentences.append(sentence)
            weights.append(weight)

    # 2. Случайный выбор на основе весов
    actual_num = min(num, len(sentences))
    if actual_num <= 0:
        print("M = 0 или файл пуст. Пропускаем дистракторы.")
        return

    probs = np.array(weights) / sum(weights)
    selected_indices = np.random.choice(len(sentences), size=actual_num, replace=False, p=probs)
    
    # 3. Генерация и сохранение
    with open(output_path, "w", encoding="utf-8") as f:
        for i, idx in enumerate(selected_indices, 1):
            sentence = sentences[idx]
            
            # Сначала используем T5 для генерации вопроса и ответа
            print(f"[{i}/{actual_num}] T5 генерирует базу для: {sentence[:40]}...")
            question, answer = t5_generator.generate_question_and_answer(sentence)
            
            # Затем Groq генерирует дистракторы
            print(f"[{i}/{actual_num}] Groq добавляет дистракторы...")
            distractors = generate_distractors(sentence, question, answer)
            
            f.write("=====================================\n")
            f.write(f"Предложение:\n{sentence}\n\n")
            f.write(f"Вопрос:\n{question}\n\n")
            f.write(f"Правильный ответ:\n{answer}\n\n")
            f.write("Дистракторы:\n")
            for j, distr in enumerate(distractors, 1):
                f.write(f"Дистрактор {j}: {distr}\n")
            f.write("=====================================\n\n")

    print(f"Файл с дистракторами (M вопросов) сохранен: {output_path}")