import torch
from datasets import load_dataset
from transformers import (
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)
from pathlib import Path
from get_model import get_model

path = Path(__file__).resolve().parent / "rugpt3-jokes"
path.mkdir(parents=True, exist_ok=True)
string_path = str(path)

def generate_sample(model, tokenizer, device, prompt: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=80,
            do_sample=True,
            temperature=0.7,
            top_k=50,
            top_p=0.9,
            no_repeat_ngram_size=2,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,  # Останавливаемся на токене </s>
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def run_finetuning(
    dataset_path: str = "data/dataset.txt",
    output_dir: str = string_path
):
    model, tokenizer = get_model()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    test_prompts = [
        "Заходит как-то",
        "Приходит студент на экзамен",
        "Вышел мужик на балкон"
    ]

    print("=== ДО ДООБУЧЕНИЯ ===")
    for p in test_prompts:
        print(f"[{p}]: {generate_sample(model, tokenizer, device, p)}\n")

    # Загружаем и токенизируем корпус анекдотов
    dataset = load_dataset("text", data_files={"train": dataset_path})

    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, max_length=128)

    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"]
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )

    # Оптимальные настройки для маленького датасета (~35-50 примеров)
    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=25,            # Оптимально для ~35 коротких текстов
        per_device_train_batch_size=4,
        learning_rate=3e-5,             # Аккуратный шаг, чтобы не сломать язык
        weight_decay=0.01,              # Легкая регуляризация против зазубривания
        warmup_steps=10,
        logging_steps=20,
        save_strategy="no",             # Не забиваем диск чекпоинтами
        fp16=torch.cuda.is_available(), # Ускорение на GPU Colab
        report_to="none"                # Отключаем лишние логи в wandb
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=tokenized_dataset["train"],
    )

    print("\n=== ЗАПУСК ОБУЧЕНИЯ ===")
    trainer.train()

    # Сохраняем итоговую модель
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    print("\n=== ПОСЛЕ ДООБУЧЕНИЯ ===")
    for p in test_prompts:
        print(f"[{p}]: {generate_sample(model, tokenizer, device, p)}\n")


if __name__ == "__main__":
    run_finetuning()