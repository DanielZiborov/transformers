import torch

from get_model import get_model

model,tokenizer = get_model()
device = "cuda" if torch.cuda.is_available() else "cpu"

def generate_text(
        prompt,
        max_length=100,
        temperature=1.0,
        top_k=50,
        top_p=0.8
):
    model.to(device)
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
   prompt: str = "What is your favorite food?"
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

if __name__ == "__main__":
    params = {
        "temperatures": (0.2, 0.8, 1.5),
        "top_ks": (5, 100, 150),
        "top_ps": (0.1, 0.5, 0.95)
    }
    get_results(params=params)
