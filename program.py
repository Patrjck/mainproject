import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
import threading
import sys
from pathlib import Path
import os
import subprocess

os.environ["TRANSFORMERS_VERBOSITY"] = "error"

from clean_text import clean_text_file
from importance import rank_sentences_by_importance
from model_rut5_multitask_finetuned import create_generator
from generate_distractors import save_stochastic_with_distractors

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Генератор тестов")
        self.root.geometry("600x600")

        self.file_path = tk.StringVar()
        self.questions_count = tk.IntVar(value=10)
        self.distractors_count = tk.IntVar(value=5)

        # UI
        tk.Label(root, text="Выберите текстовый файл:").pack(pady=5)
        frame_file = tk.Frame(root)
        frame_file.pack(pady=5)
        tk.Entry(frame_file, textvariable=self.file_path, width=50).pack(side=tk.LEFT)
        tk.Button(frame_file, text="Обзор", command=self.browse_file).pack(side=tk.LEFT, padx=5)

        tk.Label(root, text="Количество простых вопросов (N):").pack(pady=2)
        tk.Spinbox(root, from_=0, to=100, textvariable=self.questions_count).pack()

        tk.Label(root, text="Количество вопросов с дистракторами (M):").pack(pady=2)
        tk.Spinbox(root, from_=0, to=100, textvariable=self.distractors_count).pack()

        tk.Button(root, text="Запустить генерацию", command=self.start_process_thread, bg="green", fg="white").pack(pady=20)

        self.log_area = scrolledtext.ScrolledText(root, height=12)
        self.log_area.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    def log(self, message):
        self.log_area.insert(tk.END, f"{message}\n")
        self.log_area.see(tk.END)

    # Метод для совместимости с библиотеками
    def isatty(self):
        return False

    def browse_file(self):
        filename = filedialog.askopenfilename(filetypes=[("Text files", "*.txt")])
        if filename:
            self.file_path.set(filename)

    def start_process_thread(self):
        if not self.file_path.get():
            messagebox.showerror("Ошибка", "Выберите файл!")
            return
        threading.Thread(target=self.run_logic, daemon=True).start()

    def run_logic(self):
        try:
            input_path = Path(self.file_path.get()).resolve()
            base_dir = input_path.parent
            n = self.questions_count.get()
            m = self.distractors_count.get()
            
            # Константы путей
            model_path = r"D:\UTM\Diplom\rut5-finetuned"
            venv_python = r"C:\Program Files\Python310\venv_spacy\Scripts\python.exe"
            split_script = str(Path(__file__).parent / "split_sentences.py")

            self.log("--- Начало обработки ---")
            
            # 1. Очистка текста
            self.log("Очистка текста...")
            clean_output = str(base_dir / "clean_text.txt")
            clean_text_file(str(input_path), clean_output)
            
            # 2. Разбиение на предложения (вывод скрыт)
            self.log("Разбиение на предложения...")
            sentences_output = str(base_dir / "sentences.txt")
            
            # capture_output=True без вывода в консоль
            result = subprocess.run(
                [venv_python, split_script, clean_output, sentences_output],
                capture_output=True, text=True, encoding="utf-8"
            )
            
            if result.returncode != 0:
                raise RuntimeError(f"Ошибка разбиения: {result.stderr}")
            
            # 3. Ранжирование
            self.log("Ранжирование предложений...")
            rank_sentences_by_importance(sentences_output, str(base_dir / "importance.txt"))

            # 4. Инициализация T5
            self.log("Загрузка модели (подождите)...")
            generator = create_generator(model_path)

            # 5. Генерация
            if n > 0:
                self.log(f"Генерация {n} простых вопросов...")
                generator.generate_stochastic(
                    importance_path=str(base_dir / "importance.txt"),
                    results_path=str(base_dir / "results.txt"),
                    num=n
                )

            if m > 0:
                self.log(f"Генерация {m} вопросов с дистракторами...")
                save_stochastic_with_distractors(
                    importance_path=str(base_dir / "importance.txt"),
                    output_path=str(base_dir / "results_with_distractors.txt"),
                    num=m,
                    t5_generator=generator
                )
            
            self.log("Все задачи выполнены!")
            messagebox.showinfo("Готово", "Генерация завершена.")
        except Exception as e:
            self.log(f"Ошибка: {e}")
            messagebox.showerror("Ошибка", str(e))

if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()