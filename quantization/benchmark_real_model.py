import os
import time
import torch
from transformers import AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel, AutoTokenizer

MODEL_PATHS = [
    "./hf_models/distilgpt2",
    "/mnt/e/llm-amd-gpu-inference-optimization/hf_models/distilgpt2",
]

def load_model():
    for path in MODEL_PATHS:
        if os.path.exists(path):
            print(f"Loading local model from: {path}")
            try:
                model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True)
                tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
                return tokenizer, model
            except Exception as e:
                print(f"Tokenizer/model load failed from {path}: {e}")
                print("Falling back to local random model.")
                break

    config = GPT2Config(
        vocab_size=50257,
        n_positions=128,
        n_ctx=128,
        n_embd=256,
        n_layer=4,
        n_head=4,
    )
    model = GPT2LMHeadModel(config)
    tokenizer = None
    return tokenizer, model

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    tokenizer, model = load_model()
    model.to(device)
    model.eval()

    if tokenizer is not None:
        prompt = "Hello, I am testing AMD GPU inference optimization."
        inputs = tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)
    else:
        print("No tokenizer available, using random token ids.")
        input_ids = torch.randint(0, 50000, (1, 16), device=device)
        attention_mask = torch.ones_like(input_ids)

    max_new_tokens = 32

    with torch.no_grad():
        for _ in range(3):
            _ = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.time()

        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

        if device.type == "cuda":
            torch.cuda.synchronize()
        end = time.time()

    elapsed = end - start
    new_tokens = outputs.shape[1] - input_ids.shape[1]
    tps = new_tokens / elapsed if elapsed > 0 else 0

    print(f"elapsed: {elapsed:.4f}s")
    print(f"new tokens: {new_tokens}")
    print(f"tokens/sec: {tps:.2f}")

    if tokenizer is not None:
        print(tokenizer.decode(outputs[0], skip_special_tokens=True))
    else:
        print("Done.")

if __name__ == "__main__":
    main()
