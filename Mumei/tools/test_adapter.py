import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # Mumei\
import torch, config
from chat import load_model

tokenizer, model = load_model(sys.argv[1] if len(sys.argv) > 1 else getattr(config, "FINAL_ADAPTER_DIR", None))
print("MODEL TYPE:", type(model))          # kiểm tra đầu tiên

def ask(q):
    text = tokenizer.apply_chat_template([{"role": "user", "content": q}],
                                         tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                             max_new_tokens=80, do_sample=False,          # greedy
                             pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    return tokenizer.decode(out[0, ids.shape[-1]:], skip_special_tokens=True)

q = "do you like printers?"
print("ADAPTER ON :", ask(q))
with model.disable_adapter():
    print("ADAPTER OFF:", ask(q))
