# EmpathyBot: an empathetic chatbot for students

EmpathyBot listens to how a student feels (a failed exam, a lost job, interview nerves) and replies with empathy and a practical suggestion. It runs as a local web app with **voice input** and **spoken replies**.

> This is a college project. It is **not** a mental-health tool and not a substitute for professional support.

![EmpathyBot screenshot](docs/screenshot.png)

## Features
- Fine-tuned conversational language model (DialoGPT-small + LoRA) for empathetic replies
- Supportive-reply layer: caring messages with suggestions for common situations (job loss, exams, interviews, stress, loneliness, and more)
- Safety message with helpline numbers when a message mentions self-harm
- Voice input (speech to text) and spoken replies (text to speech) using the browser's Web Speech API
- Saved chat history, copy and listen buttons, light and dark theme

## Dataset
- File: `emotion-emotion_69k.csv`, derived from the **EmpatheticDialogues** dataset (64,636 rows). It is not included in this repository, so download it separately and place it next to `train.py`.
- Columns: `Situation`, `emotion`, `empathetic_dialogues` (the customer's message), `labels` (the agent's reply).

**Cleaning steps**
- Repaired about 113 rows whose text was shifted into the wrong columns
- Removed about 38% of rows where the speaker roles were swapped (the "customer" text was really an earlier agent reply)
- Removed duplicates and very short or very long texts
- Kept only listener-style replies (they address the user, ask a question or show empathy)
- Result: **29,480 clean message and reply pairs**; the model was trained on 2,500 of them, with 5% held out for validation

## Model and training
| Item | Value |
|---|---|
| Base model | `microsoft/DialoGPT-small` (GPT-2 style, about 117M parameters) |
| Method | LoRA via Hugging Face PEFT (rank 16, alpha 32, dropout 0.05; `c_attn`, `c_proj`) |
| Trainable parameters | about 1% of the model |
| Objective | Next-token prediction; loss computed only on the bot's reply tokens |
| Prompt format | `User: <message>` then `Bot: <reply>` |
| Optimizer | AdamW, learning rate 2e-4 |
| Batch size / epochs / max length | 8 / 2 / 128 tokens |
| Hardware | Laptop CPU, about 1 hour |
| Validation loss / perplexity | [fill in from your training output] |

Generation uses beam search with a repetition penalty and a no-repeat rule. Model output passes through a small safety filter, and common situations are answered by the supportive-reply layer instead of the model.

## Project structure
```
empathybot/
├── app.py              # web server, chat UI, voice features, reply logic
├── train.py            # data cleaning and LoRA fine-tuning
├── requirements.txt
├── docs/screenshot.png
└── outputs/lora_v3/    # trained LoRA adapter (small)
```

## How to run (Windows)
```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt

# 1. Train (needs emotion-emotion_69k.csv next to train.py). Saves to outputs/lora_v3
python train.py

# 2. Start the chat app. It opens http://localhost:8000
python app.py
```
Use Microsoft Edge or Google Chrome. Voice input needs a microphone permission and an internet connection (the browser's speech service). Spoken replies use the voices installed on your computer.

## Limitations
- Small model, 2,500 training examples and CPU-only training, so replies can be generic
- Messages outside the situations it was trained on can get unpredictable replies
- Not clinical advice. Please verify the helpline numbers for your country (the app uses India's Tele-MANAS 14416 and 112)

## Future work
More data and a larger model trained on a GPU, human evaluation of empathy, emotion detection before replying, and multi-turn memory.

## Credits and licences
- Dataset: EmpatheticDialogues (Rashkin et al., ACL 2019). Please check its licence; the original release is for non-commercial use.
- Base model: DialoGPT (Zhang et al., ACL 2020), `microsoft/DialoGPT-small`
- Method: LoRA (Hu et al., 2021), Hugging Face Transformers and PEFT
- Built by **Shalini Yadav** (MSc Data Science), with coding and debugging help from Claude (Anthropic)
- Code in this repository: add a LICENSE file of your choice (for example MIT)
