import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

tok = AutoTokenizer.from_pretrained("outputs/lora")
base = AutoModelForCausalLM.from_pretrained("distilgpt2")
model = PeftModel.from_pretrained(base, "outputs/lora").eval()

history = ""
print("EmpathyBot ready. Type 'quit' to exit.")
while True:
    msg = input("You: ")
    if msg.lower() == "quit":
        break
    history += f"User: {msg}\nBot:"
    ids = tok(history, return_tensors="pt", truncation=True, max_length=400)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=60, do_sample=True, top_p=0.9,
                             temperature=0.8, repetition_penalty=1.2,
                             pad_token_id=tok.eos_token_id)
    reply = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    reply = reply.split("\n")[0].strip()
    print("Bot:", reply)
    history += f" {reply}\n"
    