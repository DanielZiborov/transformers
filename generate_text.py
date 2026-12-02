import torch

from get_model import get_model

model,tokenizer = get_model()
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

def generate_text(
        prompt,
        max_length=100,
        temperature=1.0,
        top_k=50,
        top_p=0.8
):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            do_sample=True,  # Включаем вероятностную генерацию
            temperature=temperature,  # Креативность (выше = больше случайности)
            top_k=top_k,  # Ограничение словаря K самыми вероятными словами
            top_p=top_p,  # Nucleus sampling (суммарная вероятность слов)
            no_repeat_ngram_size=2,  # Защита от зацикливания фраз
            pad_token_id=tokenizer.eos_token_id
        )
    return tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

def get_results(
   params: dict,
   prompt: str = "Человек это"
):
    for k,v in params.items():
        print(f"{k} experiments")
        for value in v:
            result = generate_text(
                prompt=prompt,
                **{k: value}
            )
            print(f"{k}={value}: {result}")
        print("-------------------------------------")


def run_prompt_engineering():
    prompts = {
        "Продолжение истории": (
            "Старый маяк на краю утеса не зажигался уже двадцать лет, "
            "но этой штормовой ночью смотритель вдруг увидел в окне"
        ),
        "Деловое письмо": (
            "Тема: Перенос рабочей встречи.\n"
            "Уважаемый Алексей Викторович!\n"
            "Пишу Вам, чтобы сообщить, что наша завтрашняя встреча"
        ),
        "Диалог": (
            "Диалог в кофейне.\n"
            "Бариста: Доброе утро! Что будете заказывать?\n"
            "Клиент: Привет! Сделайте мне, пожалуйста,"
        )
    }

    print("=== ЭКСПЕРИМЕНТ 2.1: Разные задачи (стандартные параметры) ===")
    for task_name, prompt_text in prompts.items():
        print(f"\n--- Задача: {task_name} ---")
        print(generate_text(prompt=prompt_text, temperature=0.7, top_p=0.9))

    print("\n=== ЭКСПЕРИМЕНТ 2.2: Один промпт с разными параметрами ===")
    test_prompt = prompts["Продолжение истории"]

    configs = [
        {"name": "Строгий/предсказуемый", "temperature": 0.2, "top_k": 10, "top_p": 0.5},
        {"name": "Сбалансированный", "temperature": 0.7, "top_k": 50, "top_p": 0.9},
        {"name": "Креативный/хаотичный", "temperature": 1.3, "top_k": 100, "top_p": 0.95},
    ]

    for cfg in configs:
        print(f"\n--- Режим: {cfg['name']} (temp={cfg['temperature']}, top_k={cfg['top_k']}, top_p={cfg['top_p']}) ---")
        print(generate_text(
            prompt=test_prompt,
            temperature=cfg["temperature"],
            top_k=cfg["top_k"],
            top_p=cfg["top_p"]
        ))


if __name__ == "__main__":
    params = {
        "temperature": (0.2, 0.8, 1.5),
        "top_k": (5, 100, 150),
        "top_p": (0.1, 0.5, 0.95)
    }
    print("=== ЭКСПЕРИМЕНТ 1 ===")
    get_results(params=params)
    print()
    run_prompt_engineering()
