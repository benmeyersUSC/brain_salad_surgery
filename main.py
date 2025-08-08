from models.gpt_oss_20b_loader import load_model_and_tokenizer

def main():
    model, tokenizer = load_model_and_tokenizer()
    prompt = "Hello from Golden Gate Claude!"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    outputs = model.generate(**inputs, max_new_tokens=30)
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))

if __name__ == "__main__":
    main()
