from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import os

def load_model_and_tokenizer(local_dir=None):
    """
    Load GPT-OSS-20B from local directory or Hugging Face.
    """
    model_id = local_dir if local_dir and os.path.exists(local_dir) else "openai/gpt-oss-20b"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    return model, tokenizer
