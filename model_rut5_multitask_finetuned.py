import random
import torch
import numpy as np
from transformers import T5Tokenizer, T5ForConditionalGeneration
from pathlib import Path
from typing import Dict, Tuple, List

class QuestionGenerator:
    def __init__(self, model_path: str = "D:/UTM/Diplom/rut5-finetuned"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = T5Tokenizer.from_pretrained(model_path)
        self.model = T5ForConditionalGeneration.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()

    def generate_question_and_answer(self, sentence: str) -> Tuple[str, str]:
        # Генерация вопроса
        prompt_q = f"ask | {sentence}"
        inputs_q = self.tokenizer(prompt_q, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        with torch.inference_mode():
            outputs_q = self.model.generate(**inputs_q, max_length=128, num_beams=5, no_repeat_ngram_size=3, early_stopping=True)
        question = self.tokenizer.decode(outputs_q[0], skip_special_tokens=True).strip()

        # Генерация ответа
        prompt_a = f"comprehend | {sentence} Вопрос: {question}"
        inputs_a = self.tokenizer(prompt_a, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        with torch.inference_mode():
            outputs_a = self.model.generate(**inputs_a, max_length=64, num_beams=5, early_stopping=True)
        answer = self.tokenizer.decode(outputs_a[0], skip_special_tokens=True).strip()

        return question, answer

    def generate_stochastic(self, importance_path: str, results_path: str, num: int, exclude_sentences: List[str] = None):
        """Выбирает случайные предложения по весам и пишет их в results.txt"""
        sentences, weights = self._load_importance(importance_path)
        
        # Фильтруем уже использованные
        if exclude_sentences:
            indices = [i for i, s in enumerate(sentences) if s not in exclude_sentences]
            sentences = [sentences[i] for i in indices]
            weights = [weights[i] for i in indices]

        actual_num = min(num, len(sentences))
        if actual_num <= 0: return []

        probs = np.array(weights) / sum(weights)
        selected_indices = np.random.choice(len(sentences), size=actual_num, replace=False, p=probs)
        
        # Очищаем файл перед записью
        open(results_path, 'w', encoding='utf-8').close()

        results = []
        for idx in selected_indices:
            sentence = sentences[idx]
            q, a = self.generate_question_and_answer(sentence)
            res = {"sentence": sentence, "question": q, "answer": a}
            self._save_result(res, results_path)
            results.append(res)
        return results

    def _load_importance(self, file_path: str):
        sentences, weights = [], []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if "|" not in line: continue
                parts = line.split("|", 1)
                weight = float(parts[0].strip().split()[-1])
                sentence = parts[1].strip()
                sentences.append(sentence)
                weights.append(weight)
        return sentences, weights

    def _save_result(self, result: Dict, file_path: str):
        with open(file_path, "a", encoding="utf-8") as f:
            f.write(f"=====================================\n")
            f.write(f"Предложение:\n{result['sentence']}\n\n")
            f.write(f"Вопрос:\n{result['question']}\n\n")
            f.write(f"Ответ:\n{result['answer']}\n")
            f.write(f"=====================================\n\n")

def create_generator(model_path: str = None):
    return QuestionGenerator(model_path)