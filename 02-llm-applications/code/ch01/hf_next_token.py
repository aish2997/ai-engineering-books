"""Tool walkthrough: a real tokenizer and a small real model, run locally.

Needs the packages in ch01/requirements.txt and downloads about 270 MB of
model weights from the Hugging Face Hub on first run.

Run from the code/ folder:  python -m ch01.hf_next_token
"""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "HuggingFaceTB/SmolLM2-135M"


def top_tokens(logits: torch.Tensor, tokenizer, temperature: float, k: int = 5) -> str:
    """The k most likely next tokens after dividing the scores by `temperature`."""
    probs = torch.softmax(logits / temperature, dim=-1)
    top = torch.topk(probs, k)
    return "  ".join(f"{tokenizer.decode([i])!r} {p:.2f}" for p, i in zip(top.values.tolist(), top.indices.tolist()))


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"{MODEL_NAME}: {parameters / 1e6:.0f}M parameters, vocabulary of {len(tokenizer):,} tokens\n")

    # 1. Tokenisation.
    for text in [
        "Standard shipping takes 3-5 business days.",
        "My order A-1001 has not arrived.",
        "Bezorging duurt 3-5 werkdagen.",
    ]:
        ids = tokenizer(text)["input_ids"]
        print(f"{len(text)} chars -> {len(ids)} tokens: {' | '.join(tokenizer.decode([i]) for i in ids)}")
        print(f"   ids: {ids}")

    # 2. One step of next-token prediction.
    prompt = "Standard shipping usually takes"
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1]  # one score per vocabulary token, for the next position
    print(f"\nNext token after {prompt!r} ({logits.shape[0]:,} scores):")
    for temperature in (1.0, 0.5, 1.5):
        print(f"  temperature {temperature}: {top_tokens(logits, tokenizer, temperature)}")

    # 3. The full loop: generate() repeats step 2 and samples each time.
    def complete(**settings) -> str:
        output = model.generate(**inputs, max_new_tokens=12, pad_token_id=tokenizer.eos_token_id, **settings)
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        return tokenizer.decode(new_tokens, skip_special_tokens=True).replace("\n", " ")

    print("\nGreedy (do_sample=False), twice:")
    for _ in range(2):
        print("  ...", complete(do_sample=False))
    for temperature in (0.7, 1.5):
        torch.manual_seed(0)
        print(f"Sampling, temperature {temperature}, top_p 0.9, three times:")
        for _ in range(3):
            print("  ...", complete(do_sample=True, temperature=temperature, top_p=0.9))


if __name__ == "__main__":
    main()
