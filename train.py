import math, re, torch
import pandas as pd
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM, TrainingArguments,
                          Trainer, DataCollatorForSeq2Seq)
from peft import LoraConfig, get_peft_model

# ---------------- settings ----------------
DATA_FILE  = "emotion-emotion_69k.csv"   # keep this file next to train.py
MODEL      = "microsoft/DialoGPT-small"   # or "distilgpt2" (smaller, faster, weaker)
SAVE_DIR   = "outputs/lora_v3"
MAX_ROWS   = 2500      # training examples (lower = faster). With distilgpt2 you can use 4000
EPOCHS     = 2
MAX_LEN    = 128
# ------------------------------------------

def clean_text(s):
    s = re.sub(r"^\s*Customer\s*:", "", str(s))
    s = re.sub(r"\n\s*Agent\s*:\s*$", "", s)
    return s.strip()

def load_pairs(path):
    df = pd.read_csv(path)
    rows = []
    for _, r in df.iterrows():
        if pd.notna(r.get("Unnamed: 5")):
            # ~100 rows are shifted by one column in this file
            user, bot, sit = clean_text(r["labels"]), str(r["Unnamed: 5"]).strip(), str(r["Situation"])
        else:
            user, bot, sit = clean_text(r["empathetic_dialogues"]), str(r["labels"]).strip(), str(r["Situation"])
        rows.append((sit, user, bot))
    out, seen = [], {}
    for sit, user, bot in rows:
        prev_bots = seen.setdefault(sit, set())
        # ~38% of rows are role-swapped (the "customer" text is an earlier agent reply): drop them
        swapped = user in prev_bots
        prev_bots.add(bot)
        if swapped or not user or not bot or user == "nan" or bot == "nan":
            continue
        if len(bot.split()) < 3 or len(user) > 250 or len(bot) > 200:
            continue
        out.append({"user": user, "bot": bot})
    out = pd.DataFrame(out).drop_duplicates()
    # keep listener-style replies (address the user, ask a question, or show empathy);
    # drop replies that just tell the replier's own story
    pat = (r"\b(?:you|your|you're|sorry|hope|congrat\w*|glad|sounds?|wow|awesome|great|"
           r"sad|happy|understand|feel\w*)\b")
    keep = out["bot"].str.contains(pat, case=False) | out["bot"].str.contains(r"\?")
    out = out[keep]
    return out.sample(frac=1, random_state=42).reset_index(drop=True)

pairs = load_pairs(DATA_FILE)
print(f"Clean pairs: {len(pairs)}")
print(pairs.iloc[0].to_dict())
pairs = pairs.iloc[:MAX_ROWS]

tok = AutoTokenizer.from_pretrained(MODEL)
tok.pad_token = tok.eos_token

def tokenize(ex):
    prompt = f"User: {ex['user']}\nBot:"
    full = prompt + " " + ex["bot"] + tok.eos_token
    p_ids = tok(prompt, truncation=True, max_length=MAX_LEN)["input_ids"]
    enc = tok(full, truncation=True, max_length=MAX_LEN)
    labels = ([-100] * len(p_ids) + enc["input_ids"][len(p_ids):])[:len(enc["input_ids"])]
    enc["labels"] = labels            # loss only on the bot's reply
    return enc

ds = Dataset.from_pandas(pairs).train_test_split(test_size=0.05, seed=42)
cols = ds["train"].column_names
keep = lambda e: any(l != -100 for l in e["labels"])
train = ds["train"].map(tokenize, remove_columns=cols).filter(keep)
valid = ds["test"].map(tokenize, remove_columns=cols).filter(keep)
print(f"Train examples: {len(train)} | Validation: {len(valid)}")

model = AutoModelForCausalLM.from_pretrained(MODEL)
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                  target_modules=["c_attn", "c_proj"], fan_in_fan_out=True,
                  task_type="CAUSAL_LM")
model = get_peft_model(model, lora)
model.print_trainable_parameters()

args = TrainingArguments(
    output_dir="outputs/checkpoints",
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=8,
    learning_rate=2e-4,
    logging_steps=50,
    save_strategy="no",
    fp16=torch.cuda.is_available(),
    report_to="none",
)
trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=valid,
                  data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
trainer.train()

loss = trainer.evaluate()["eval_loss"]
print(f"Validation loss: {loss:.3f} | Perplexity: {math.exp(loss):.2f}")

model.save_pretrained(SAVE_DIR)
tok.save_pretrained(SAVE_DIR)
print("Saved to", SAVE_DIR)