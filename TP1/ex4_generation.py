import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

SEED = 42  # TODO
torch.manual_seed(SEED)

model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

prompt = "The future of artificial intelligence is"
inputs = tokenizer(prompt, return_tensors="pt")

outputs = model.generate(
    **inputs,
    max_length=50,
)

text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(text)

def generate_once(seed, penalty):
    torch.manual_seed(seed)
    out = model.generate(
        **inputs,
        max_length=50,
        do_sample=True,
        temperature=2,
        top_k=50,
        top_p=0.95,
        repetition_penalty=penalty,
    )
    return tokenizer.decode(out[0], skip_special_tokens=True)

"""for s in [1, 2, 3, 4, 5]:
    print("SEED", s)
    print(generate_once(s))
    print("-" * 40)"""
"""
print(" SANS pénalité température à 2 ")
print(generate_once(3, 1.0))
print("AVEC pénalité élevée température à 2")
print(generate_once(3, 2.0))"""

def generate_with_temp(seed, temp):
    torch.manual_seed(seed)
    out = model.generate(
        **inputs,
        max_length=50,
        do_sample=True,
        temperature=temp,
        top_k=50,
        top_p=0.95,
    )
    return tokenizer.decode(out[0], skip_special_tokens=True)

for temp in [0.1, 2.0]:
    print(f"Température = {temp} ")
    print(generate_with_temp(42, temp))

out_beam = model.generate(
    **inputs,
    max_length=50,
    num_beams=5,
    early_stopping=True
)
txt_beam = tokenizer.decode(out_beam[0], skip_special_tokens=True)
print(txt_beam)
        
import time

for n_beams in [5, 10, 20]:
    t0 = time.perf_counter()
    out_beam = model.generate(
        **inputs,
        max_length=50,
        num_beams=n_beams,
        early_stopping=True
    )
    dt = time.perf_counter() - t0
    txt_beam = tokenizer.decode(out_beam[0], skip_special_tokens=True)
    print(f"=== num_beams={n_beams} | temps={dt:.3f}s ===")
    print(txt_beam)
    print("-" * 40)