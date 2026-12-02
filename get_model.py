from torch.fx.experimental.symbolic_shapes import lru_cache
from transformers import AutoTokenizer, AutoModelForCausalLM

@lru_cache
def get_model():
    model_name = "ai-forever/rugpt3small_based_on_gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    return model, tokenizer