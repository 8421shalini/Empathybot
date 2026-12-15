import json, os, re, time, uuid, threading, random, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 8000
DB = "chats.json"
CANDIDATES = ["outputs/lora_v3", "outputs/lora_v2", "outputs/lora"]   # newest model found is used
lock = threading.Lock()

tok = model = torch = None
BASE_NAME = "fine-tuned model"

FALLBACKS = [
    "I’m sorry you’re going through this. Do you want to tell me more about it?",
    "That sounds hard. I’m here and listening, so take your time.",
    "Thank you for sharing that with me. How are you feeling right now?",
    "It makes sense that you feel this way. What happened?",
]

CRISIS_RE = re.compile(
    r"\b(suicid\w*|kill(?:ing)? myself|end(?:ing)? my life|want to die|wanna die|"
    r"don'?t want to live|hurt(?:ing)? myself|harm(?:ing)? myself|self[- ]?harm|"
    r"cut(?:ting)? myself|take my own life)\b", re.I)

CRISIS_REPLY = (
    "I’m really sorry you’re in this much pain, and I’m glad you told me. I’m only a small "
    "college project, so I can’t give you the support you deserve right now. Please reach out "
    "to someone you trust, or call Tele-MANAS at 14416 (India). If you are in immediate danger, "
    "call 112 or go to the nearest emergency room. You don’t have to go through this alone."
)


# ---------------------------------------------------------------------------
# Supportive replies: for common situations the bot gives a caring reply plus
# a practical suggestion. Anything not matched here goes to the fine-tuned model.
# ---------------------------------------------------------------------------
SUPPORT = [
    (r"^\s*(?:hi+|hello+|hey+|good (?:morning|afternoon|evening))(?:\s+[a-z]{2,15})?[\s!.,]*$", [
        "Hello! I’m here to listen. How are you feeling today?",
        "Hi there! What’s on your mind today?"]),
    (r"\b(?:thanks|thank you|thankyou)\b", [
        "You’re welcome. I’m glad I could help. I’m here whenever you want to talk.",
        "Anytime. Take care of yourself, and come back if you want to talk."]),
    (r"\b(?:bye|goodbye|see you)\b", [
        "Take care of yourself. I’m here whenever you want to talk again."]),
    (r"\b(?:los(?:t|e|ing)\s+(?:my\s+|the\s+|a\s+)?(?:job|work|position)|laid off|fired|terminated|"
     r"was let go|got let go|unemployed|no job|(?:quit|left|resigned from)\s+(?:my\s+|the\s+)?job|"
     r"job\s+(?:is\s+)?gone)\b", [
        "I’m so sorry about your job. It’s natural to feel upset, but please don’t be too hard on "
        "yourself. Better luck next time. Take a day to rest, then update your resume and start "
        "applying again. Just keep trying your best, and a better opportunity will come.",
        "That sounds really tough, and I’m sorry. Losing a job doesn’t reduce your worth, so please "
        "don’t feel sad about it. Use this time to learn a new skill, reach out to people you know, "
        "and apply step by step. You will get better opportunities ahead."]),
    (r"rejected|rejection|not selected|did(?:n'?t| not) get selected|did(?:n'?t| not) get the (?:job|offer)|"
     r"(?:couldn'?t|could not) (?:crack|clear) (?:the )?(?:interview|round|placement)|"
     r"failed (?:the |my )?(?:interview|round)", [
        "I’m sorry it didn’t work out this time. One rejection doesn’t mean you’re not good enough. "
        "Ask for feedback if you can, practise the questions you found hard, and keep applying. "
        "The next interview may be the one.",
        "That’s disappointing, and it’s okay to feel upset for a while. Don’t lose hope. Every "
        "interview teaches you something, so note what went well, improve what didn’t, and try again. "
        "Better opportunities are coming."]),
    (r"\b(?:fail(?:ed)?|flunked|didn'?t pass|did not pass|low marks|bad marks|poor marks|low grades|"
     r"bad grades|backlog|low score)\b", [
        "I’m sorry. I know how much effort you put in. One exam doesn’t decide your future. Look at "
        "the questions you got wrong, make a small study plan, and ask a teacher or friend for help. "
        "You can do better next time.",
        "That feels bad, and it’s okay to be upset. Don’t be too hard on yourself. Find out which "
        "topics were weak, revise them in small daily chunks, and talk to your teacher about how to "
        "improve. You will do better next time."]),
    (r"\b(?:break ?up|broke up|dumped|heart ?broken|cheated on me|left me)\b", [
        "I’m really sorry you’re going through this. Heartbreak hurts, and it’s okay to cry and take "
        "your time. Talk to a friend or family member you trust, keep to your daily routine, and do "
        "small things that make you feel a little better. This pain will ease with time.",
        "That sounds painful, and I’m sorry. Give yourself time to heal. Stay connected with people "
        "who care about you, and try to rest, eat well and go outside for a walk each day."]),
    (r"\b(?:lonely|loneliness|homesick|no friends|miss(?:ing)? (?:my )?(?:family|home|mom|mother|dad|"
     r"father|parents|friends|sister|brother|hometown))\b", [
        "It’s natural to miss the people you love. Try calling or video-chatting with them today, and "
        "make a small plan like a walk or a meal with a classmate. You’re not alone, and it will get "
        "easier.",
        "I’m sorry you’re feeling this way. Reach out to one person today, even with a short message. "
        "Joining a club or study group can also help you feel more connected."]),
    (r"\b(?:can'?t sleep|cannot sleep|insomnia|sleepless|no sleep)\b", [
        "Not sleeping is exhausting. Try keeping your phone away an hour before bed, going to bed at "
        "the same time every night, and taking a few slow, deep breaths. If it continues for many "
        "days, please talk to a doctor."]),
    (r"\b(?:project|code|program|assignment|model|app)\b.{0,30}\b(?:not working|isn'?t working|"
     r"doesn'?t work|error|bug|stuck|failing|crash\w*)\b", [
        "Debugging can be frustrating, but you’re closer than you think. Take a short break, read the "
        "error message slowly, and test one small part at a time. You can also ask a friend or search "
        "the error. You will solve it.",
        "I understand how annoying that is. Try to break the problem into small steps and check each "
        "one. A short walk can also help you see the problem differently. Don’t give up, you can fix it."]),
    (r"\b(?:presentation|viva|seminar|demo|interview|exam|test)\b.{0,25}\btomorrow\b|"
     r"\btomorrow\b.{0,25}\b(?:presentation|viva|seminar|demo|interview|exam|test)\b|\bpresentation\b", [
        "That’s an important day. Feeling a little nervous is normal. Go over your key points once, "
        "keep your slides simple, take a few slow, deep breaths, and get a good night’s sleep. Speak "
        "slowly and clearly, and remember you’ve worked hard on this. You will do great.",
        "Good luck for tomorrow! Practise your opening lines once out loud, keep a glass of water "
        "nearby, and sleep well tonight. A bit of nervousness is okay. Just do your best, and you "
        "will do well."]),
    (r"\b(?:nervous|anxious|anxiety|scared|afraid|worried|worry|panic|tense)\b", [
        "It’s normal to feel nervous, and it shows you care. Take a few slow, deep breaths, go over "
        "your key points once, and get a good night’s sleep. You have prepared for this, so just do "
        "your best.",
        "I understand, those nerves are common. Try slow breathing for a minute, break the task into "
        "small steps, and remind yourself of times you handled something difficult. You’ve got this."]),
    (r"\b(?:stress|stressed|overwhelm\w*|burn(?:ed|t)? ?out|exhausted|too much (?:work|pressure)|"
     r"pressure|can'?t cope)\b", [
        "That sounds like a lot, and it’s okay to feel overwhelmed. Write down everything you need to "
        "do, pick the one most important task, and take short breaks. If it keeps feeling too heavy, "
        "talk to someone you trust.",
        "I’m sorry you’re under so much pressure. Try to take things one step at a time, rest when you "
        "can, and ask for help from a friend, teacher or family member."]),
    (r"\b(?:sad|down|depressed|upset|unhappy|hopeless|empty|crying|cry|"
     r"not (?:feeling|doing) (?:good|well|okay|ok|great)|not (?:happy|okay|ok|good|well)|"
     r"feel(?:ing)? (?:bad|terrible|awful|low))\b", [
        "I’m sorry you’re feeling this way. It’s okay to have days like this. Try talking to someone "
        "you trust, take a short walk or listen to music, and be gentle with yourself. Do you want to "
        "tell me what’s on your mind?",
        "That sounds hard, and I’m here to listen. A short walk, some water and a chat with a friend "
        "can help a little. If this feeling lasts for many days, please consider talking to a "
        "counsellor. What has been bothering you?"]),
    (r"\b(?:angry|furious|mad at|annoyed|irritated|frustrated|hate)\b", [
        "I’m sorry you’re feeling so angry. It’s okay to feel this way. Try a few slow, deep breaths or "
        "a short walk before you react. When you feel calmer, talk it through with someone you trust. "
        "Do you want to tell me what happened?",
        "That sounds really upsetting, and your feelings are valid. Give yourself a few minutes to cool "
        "down: drink some water, step outside or listen to calming music. You can also write down what "
        "made you angry. What happened?",
        "I hear you. Anger is a natural reaction when something feels unfair. Before you respond to "
        "anyone, pause and breathe slowly for a minute, then decide what you want to say. I’m here to "
        "listen if you want to share."]),
    (r"\b(?:got (?:a |the |my |an )?(?:first )?(?:job|offer|promotion|placed|selected|distinction|"
     r"admission)|passed|cleared|promoted|selected|won|excited|proud|good news|so happy|very happy|"
     r"really happy|glad)\b", [
        "That’s wonderful, congratulations! You worked hard for this, so enjoy it. Share the news with "
        "the people who support you. What are you most excited about?",
        "That’s great to hear, well done! Celebrate this moment, and keep up the good work."]),
]
SUPPORT = [(re.compile(p, re.I), v) for p, v in SUPPORT]


def support_reply(text):
    for pattern, replies in SUPPORT:
        if pattern.search(text):
            return random.choice(replies)
    return None


# ---------------------------------------------------------------------------
# Identity and small talk (the model never saw these in its training data)
# ---------------------------------------------------------------------------
STOP_NAMES = {"not", "so", "very", "too", "wrong", "bad", "good", "nice", "stupid", "dumb",
              "silly", "funny", "also", "now", "what", "a", "an", "the"}
NAME_SET = re.compile(r"(?:your name is|call you|i(?:'ll| will) call you|let'?s call you|"
                      r"name you|you are called|i name you)\s+([A-Za-z]{2,20})\b", re.I)
BAD_RE = re.compile(r"\b(?:sex\w*|sleep with|naked|nude|porn\w*|fuck\w*|shit|bitch|asshole|damn|"
                    r"stupid|idiot|kill\w*|die|dead|drugs?|weed|alcohol|drunk|gun)\b", re.I)


def bot_name(messages):
    name = "EmpathyBot"
    for m in messages:
        if m["role"] == "user":
            f = NAME_SET.search(m["content"])
            if f and f.group(1).lower() not in STOP_NAMES:
                name = f.group(1).capitalize()
    return name


def identity_reply(messages):
    text = messages[-1]["content"]
    f = NAME_SET.search(text)
    if f and f.group(1).lower() not in STOP_NAMES:
        return (f"Nice to meet you! I like the name {f.group(1).capitalize()}, so you can call me "
                "that. How are you feeling today?")
    if re.search(r"\b(?:what(?:'s| is)|tell me|say) your name\b|\bwho are you\b|"
                 r"\bwhat should i call you\b|\byour name\b", text, re.I):
        return (f"My name is {bot_name(messages)}. I’m an empathy chatbot, a college project developed "
                "by Shalini. I’m here to listen to how you feel.")
    if re.search(r"\bhow are you\b|\bhow do you do\b", text, re.I):
        return "I’m doing well, thank you for asking. How are you feeling today?"
    if re.search(r"\bare you (?:a )?(?:robot|bot|human|real|ai|person)\b|"
                 r"\bwho (?:made|created|developed|built|designed) you\b", text, re.I):
        return ("I’m an AI chatbot, not a person. I was built as a college project by Shalini using a "
                "fine-tuned language model, and I’m here to listen.")
    if re.search(r"\bwhat can you do\b|\bhow can you help\b", text, re.I):
        return ("I can listen to how you feel and share a few supportive suggestions, for example about "
                "exams, interviews, stress or loneliness. Tell me what’s on your mind.")
    return None


def load_model():
    global tok, model, torch, BASE_NAME
    import torch as _torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel, PeftConfig
    torch = _torch
    lora_dir = next((d for d in CANDIDATES if os.path.isdir(d)), None)
    if lora_dir is None:
        raise SystemExit("No trained model found in the outputs folder. Run train.py first.")
    print("Loading model from", lora_dir)
    tok = AutoTokenizer.from_pretrained(lora_dir)
    tok.truncation_side = "left"          # keep the newest text if the prompt is too long
    cfg = PeftConfig.from_pretrained(lora_dir)
    BASE_NAME = cfg.base_model_name_or_path
    try:                                   # use the saved copy first, so it also works offline
        base = AutoModelForCausalLM.from_pretrained(BASE_NAME, local_files_only=True)
    except Exception:
        base = AutoModelForCausalLM.from_pretrained(BASE_NAME)
    model = PeftModel.from_pretrained(base, lora_dir).eval()
    print("Model ready.")


def load_db():
    if os.path.exists(DB):
        try:
            with open(DB, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_db(db):
    with open(DB, "w", encoding="utf-8") as f:
        json.dump(db, f, ensure_ascii=False, indent=2)


def tidy(text):
    text = re.sub(r"\s+", " ", text.split("\n")[0]).strip()
    if text and text[-1] not in ".!?":
        cut = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
        if cut > 15:
            text = text[:cut + 1]
    return text


def generate_reply(messages):
    last = messages[-1]["content"]
    if CRISIS_RE.search(last):
        return CRISIS_REPLY
    ident = identity_reply(messages)
    if ident:
        return ident
    sup = support_reply(last)
    if sup:
        return sup
    prompt = "User: " + last + "\nBot:"
    ids = tok(prompt, return_tensors="pt", truncation=True, max_length=300)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=48, num_beams=3, do_sample=False,
                             repetition_penalty=1.2, no_repeat_ngram_size=3,
                             early_stopping=True, pad_token_id=tok.eos_token_id)
    text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    reply = tidy(text)
    if len(reply.split()) < 3 or BAD_RE.search(reply):   # empty, too short or unsuitable -> gentle fallback
        reply = random.choice(FALLBACKS)
    return reply


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EmpathyBot</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='8' fill='%231b6f80'/%3E%3Cpath d='M16 24l-6.2-6.1a4.2 4.2 0 0 1 6-5.9l.2.2.2-.2a4.2 4.2 0 0 1 6 5.9z' fill='white'/%3E%3C/svg%3E">
<style>
:root{
  --bg:#eef2f3; --surface:#ffffff; --surface2:#f4f8f8; --ink:#14313a; --muted:#5d7780;
  --line:#d9e3e6; --brand:#1b6f80; --brand-ink:#ffffff; --brand-soft:#dcedf0;
  --ok:#2f9a72; --rec:#d8452f; --focus:#1b6f80;
}
:root[data-theme="dark"]{
  --bg:#0e1a1f; --surface:#14262c; --surface2:#1a3139; --ink:#e6f0f2; --muted:#93aab1;
  --line:#243d46; --brand:#4fb0c4; --brand-ink:#08222a; --brand-soft:#1b3a44;
  --ok:#5cc29a; --rec:#ff7a63; --focus:#4fb0c4;
}
*{box-sizing:border-box;margin:0;padding:0}
[hidden]{display:none!important}
html,body{height:100%}
body{font-family:"Segoe UI Variable Text","Segoe UI",system-ui,-apple-system,Roboto,sans-serif;font-size:15px;line-height:1.55;color:var(--ink);background:var(--bg)}
button{font:inherit;color:inherit;cursor:pointer;background:none;border:0}
button:focus-visible,textarea:focus-visible,.item:focus-visible{outline:2px solid var(--focus);outline-offset:2px}
.app{display:flex;height:100%}

/* sidebar */
.side{width:284px;flex:none;background:var(--surface);border-right:1px solid var(--line);display:flex;flex-direction:column;padding:18px 14px 14px;z-index:20}
.brand{display:flex;align-items:center;gap:11px;padding:0 6px 18px}
.mark{width:38px;height:38px;border-radius:10px;background:var(--brand);color:var(--brand-ink);display:grid;place-items:center;flex:none}
.mark.big{width:56px;height:56px;border-radius:14px}
.brand b{display:block;font-size:17px;font-weight:650;letter-spacing:-.01em}
.brand small{color:var(--muted);font-size:12.5px}
.btn-new{display:flex;align-items:center;justify-content:center;gap:8px;background:var(--brand);color:var(--brand-ink);border-radius:10px;padding:11px 14px;font-weight:600;margin-bottom:18px}
.btn-new:hover{filter:brightness(1.07)}
.side-title{font-size:13px;color:var(--muted);padding:0 8px 6px;font-weight:600}
#list{flex:1;overflow-y:auto;margin:0 -4px;padding:0 4px}
.item{display:flex;align-items:center;gap:6px;padding:9px 10px;border-radius:9px;cursor:pointer;color:var(--ink)}
.item span{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:14px}
.item:hover{background:var(--surface2)}
.item.active{background:var(--brand-soft);font-weight:600}
.item button{color:var(--muted);padding:3px;border-radius:6px;display:grid;opacity:0}
.item:hover button,.item:focus-within button{opacity:1}
.item button:hover{color:var(--rec)}
.empty-list{color:var(--muted);font-size:13.5px;padding:8px 10px}
.side-foot{border-top:1px solid var(--line);padding-top:12px;margin-top:8px;font-size:12.5px;color:var(--muted);display:flex;flex-direction:column;gap:8px}
.link{color:var(--muted);text-align:left;text-decoration:underline;text-underline-offset:3px;width:fit-content}
.link:hover{color:var(--rec)}

/* main */
.main{flex:1;display:flex;flex-direction:column;min-width:0}
.top{display:flex;align-items:center;gap:12px;padding:12px 24px;background:var(--surface);border-bottom:1px solid var(--line)}
.title{flex:1;min-width:0}
.title b{display:block;font-size:16px;font-weight:650;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.status{display:flex;align-items:center;gap:6px;font-size:12.5px;color:var(--muted)}
.dot{width:8px;height:8px;border-radius:50%;background:var(--ok)}
.tools{display:flex;align-items:center;gap:8px}
.toggle{display:flex;align-items:center;gap:7px;border:1px solid var(--line);border-radius:999px;padding:6px 13px 6px 11px;font-size:13.5px;color:var(--muted);background:var(--surface)}
.toggle[aria-pressed="true"]{border-color:var(--brand);color:var(--brand);background:var(--brand-soft);font-weight:600}
.icon-btn{width:38px;height:38px;border-radius:10px;display:grid;place-items:center;color:var(--muted)}
.icon-btn:hover{background:var(--surface2);color:var(--ink)}
.menu{display:none}

.feed{flex:1;overflow-y:auto;padding:28px 24px 12px}
.col{max-width:740px;margin:0 auto;display:flex;flex-direction:column;gap:22px}
.msg{display:flex;gap:12px}
.msg.user{justify-content:flex-end}
.av{width:32px;height:32px;border-radius:9px;background:var(--brand);color:var(--brand-ink);display:grid;place-items:center;flex:none;margin-top:2px}
.body{min-width:0;max-width:82%}
.txt{white-space:pre-wrap;word-wrap:break-word}
.msg.bot .txt{padding-top:4px}
.msg.err .txt{color:var(--rec)}
.bubble{background:var(--brand);color:var(--brand-ink);padding:10px 15px;border-radius:16px 16px 4px 16px;white-space:pre-wrap;word-wrap:break-word}
.meta{display:flex;align-items:center;gap:4px;margin-top:5px;color:var(--muted);font-size:12.5px;min-height:26px}
.msg.user .meta{justify-content:flex-end}
.act{display:flex;align-items:center;gap:5px;padding:3px 8px;border-radius:7px;color:var(--muted);font-size:12.5px}
.act:hover{background:var(--surface2);color:var(--ink)}
.act.on{color:var(--brand);background:var(--brand-soft);font-weight:600}
.time{margin-right:6px}
.typing{display:flex;gap:5px;padding:12px 0}
.typing i{width:7px;height:7px;border-radius:50%;background:var(--muted);opacity:.5;animation:bob 1.1s infinite}
.typing i:nth-child(2){animation-delay:.15s}.typing i:nth-child(3){animation-delay:.3s}
@keyframes bob{0%,60%,100%{transform:translateY(0)}30%{transform:translateY(-5px);opacity:1}}

.hero{max-width:560px;margin:7vh auto 0;text-align:left}
.hero .mark{margin-bottom:20px}
.hero h1{font-size:30px;line-height:1.2;font-weight:650;letter-spacing:-.02em;margin-bottom:10px}
.hero p{color:var(--muted);margin-bottom:24px;max-width:46ch}
.starters{display:flex;flex-direction:column;gap:8px}
.starter{text-align:left;padding:12px 16px;border:1px solid var(--line);background:var(--surface);border-radius:12px;font-size:14.5px}
.starter:hover{border-color:var(--brand);background:var(--brand-soft)}

/* composer */
.composer-wrap{padding:8px 24px 14px}
.inner{max-width:740px;margin:0 auto}
.speakbar{display:flex;align-items:center;gap:10px;margin:0 auto 8px;padding:7px 8px 7px 14px;border:1px solid var(--line);background:var(--surface);border-radius:999px;width:fit-content;font-size:13.5px;color:var(--muted)}
.speakbar button{display:flex;align-items:center;gap:5px;padding:4px 11px;border-radius:999px;background:var(--surface2);color:var(--ink);font-weight:600;font-size:13px}
.speakbar button:hover{background:var(--brand-soft)}
.eq{display:flex;align-items:center;gap:3px;height:22px}
.eq i{width:3px;height:5px;border-radius:2px;background:var(--brand);animation:eq 1s ease-in-out infinite}
.eq i:nth-child(2){animation-delay:.12s}.eq i:nth-child(3){animation-delay:.24s}
.eq i:nth-child(4){animation-delay:.36s}.eq i:nth-child(5){animation-delay:.48s}
@keyframes eq{0%,100%{height:5px}50%{height:20px}}
.composer{display:flex;align-items:flex-end;gap:6px;background:var(--surface);border:1px solid var(--line);border-radius:16px;padding:8px 8px 8px 16px;transition:border-color .15s}
.composer:focus-within{border-color:var(--brand)}
.composer.listening{border-color:var(--rec)}
.composer.listening .eq i{background:var(--rec)}
textarea{flex:1;border:0;outline:0;resize:none;font:inherit;background:transparent;color:var(--ink);padding:8px 0;max-height:140px;line-height:1.5}
textarea::placeholder{color:var(--muted)}
.mic{color:var(--muted)}
.mic.on{background:var(--rec);color:#fff}
.mic.on:hover{background:var(--rec);color:#fff}
.send{width:38px;height:38px;border-radius:10px;background:var(--brand);color:var(--brand-ink);display:grid;place-items:center;flex:none}
.send:hover{filter:brightness(1.07)}
.send:disabled{opacity:.45;cursor:not-allowed}
.fine{text-align:center;font-size:12.5px;color:var(--muted);margin-top:10px}
.toast{position:fixed;left:50%;bottom:92px;transform:translateX(-50%);background:var(--ink);color:var(--bg);padding:9px 16px;border-radius:10px;font-size:13.5px;z-index:50;max-width:90vw}
.scrim{display:none}

@media(max-width:860px){
  .side{position:fixed;inset:0 auto 0 0;transform:translateX(-102%);transition:transform .2s;box-shadow:0 0 30px rgba(0,0,0,.2)}
  .side.open{transform:none}
  .scrim.open{display:block;position:fixed;inset:0;background:rgba(0,0,0,.35);z-index:15}
  .menu{display:grid}
  .top{padding:10px 14px}.feed{padding:20px 14px 8px}.composer-wrap{padding:6px 14px 12px}
  .toggle .lbl{display:none}.toggle{padding:6px 9px}
  .body{max-width:88%}.hero h1{font-size:25px}
}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style></head><body>
<div class="app">
  <aside class="side" id="side">
    <div class="brand"><div class="mark" data-i="heart" data-s="20"></div><div><b>EmpathyBot</b><small>Student support companion</small></div></div>
    <button class="btn-new" id="newBtn" data-i="plus">New chat</button>
    <div class="side-title">Recent chats</div>
    <div id="list"></div>
    <div class="side-foot">
      <button class="link" id="clearAll">Clear all history</button>
      <span>Model: __MODEL__ with LoRA</span>
    </div>
  </aside>
  <div class="scrim" id="scrim"></div>
  <main class="main">
    <header class="top">
      <button class="icon-btn menu" id="menuBtn" data-i="menu" title="Open chat list" aria-label="Open chat list"></button>
      <div class="title"><b id="chatTitle">New conversation</b><span class="status"><i class="dot"></i>Online</span></div>
      <div class="tools">
        <button class="toggle" id="autoBtn" aria-pressed="true" data-i="volume" data-s="16"><span class="lbl" id="autoLabel">Voice replies on</span></button>
        <button class="icon-btn" id="themeBtn" title="Switch theme" aria-label="Switch theme"></button>
      </div>
    </header>
    <section class="feed" id="feed" aria-live="polite"></section>
    <footer class="composer-wrap"><div class="inner">
      <div class="speakbar" id="speakbar" hidden>
        <div class="eq"><i></i><i></i><i></i><i></i><i></i></div>Reading the reply aloud
        <button id="stopBtn" data-i="stop" data-s="14">Stop</button>
      </div>
      <div class="composer" id="composer">
        <textarea id="input" rows="1" placeholder="Type how you’re feeling, or use the microphone" aria-label="Message"></textarea>
        <div class="eq" id="eq" hidden><i></i><i></i><i></i><i></i><i></i></div>
        <button class="icon-btn mic" id="micBtn" data-i="mic" title="Speak your message" aria-label="Speak your message"></button>
        <button class="send" id="sendBtn" data-i="send" title="Send message" aria-label="Send message"></button>
      </div>
      <p class="fine">EmpathyBot is a college project and can make mistakes. It is not a substitute for professional support.</p>
    </div></footer>
  </main>
</div>
<script>
const $ = s => document.querySelector(s);
const P = {
  heart:'<path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/>',
  plus:'<path d="M5 12h14"/><path d="M12 5v14"/>',
  mic:'<path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" x2="12" y1="19" y2="22"/>',
  send:'<path d="m22 2-7 20-4-9-9-4Z"/><path d="M22 2 11 13"/>',
  volume:'<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/>',
  copy:'<rect width="14" height="14" x="8" y="8" rx="2" ry="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/>',
  sun:'<circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/>',
  moon:'<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>',
  menu:'<line x1="4" x2="20" y1="12" y2="12"/><line x1="4" x2="20" y1="6" y2="6"/><line x1="4" x2="20" y1="18" y2="18"/>',
  x:'<path d="M18 6 6 18"/><path d="m6 6 12 12"/>',
  stop:'<rect width="12" height="12" x="6" y="6" rx="2"/>'
};
const svg = (n, s=18) => '<svg viewBox="0 0 24 24" width="'+s+'" height="'+s+'" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'+P[n]+'</svg>';
document.querySelectorAll('[data-i]').forEach(el => el.insertAdjacentHTML('afterbegin', svg(el.dataset.i, +(el.dataset.s||18)) + (el.textContent.trim() && el.tagName==='BUTTON' && !el.classList.contains('toggle') ? ' ' : '')));

const feed = $('#feed'), input = $('#input'), sendBtn = $('#sendBtn');
let currentId = null, busy = false, autoSpeak = true, voiceTurn = false;
const store = {
  get(k){ try{ return localStorage.getItem(k); }catch(e){ return null; } },
  set(k,v){ try{ localStorage.setItem(k,v); }catch(e){} }
};
async function api(path, opts){ const r = await fetch(path, opts); if(!r.ok) throw new Error(r.status); return r.json(); }
function toast(msg){
  const t = document.createElement('div'); t.className='toast'; t.textContent=msg; document.body.append(t);
  setTimeout(()=>t.remove(), 3200);
}
const fmtTime = t => t ? new Date(t*1000).toLocaleTimeString([], {hour:'numeric', minute:'2-digit'}) : '';

/* theme */
function applyTheme(t){ document.documentElement.dataset.theme = t; $('#themeBtn').innerHTML = svg(t==='dark'?'sun':'moon', 18); store.set('theme', t); }
applyTheme(store.get('theme') || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'));
$('#themeBtn').onclick = () => applyTheme(document.documentElement.dataset.theme==='dark' ? 'light' : 'dark');

/* spoken replies */
const synth = window.speechSynthesis;
let voice = null, cur = null;
function pickVoice(){
  if(!synth) return;
  const vs = synth.getVoices();
  voice = vs.find(v=>/en-IN/i.test(v.lang) && /natural|online/i.test(v.name))
       || vs.find(v=>/en-IN/i.test(v.lang))
       || vs.find(v=>/^en/i.test(v.lang) && /natural|online|aria|jenny|zira/i.test(v.name))
       || vs.find(v=>/^en/i.test(v.lang)) || null;
}
if(synth){ pickVoice(); synth.onvoiceschanged = pickVoice; }
function setSpeaking(on, btn){
  $('#speakbar').hidden = !on;
  document.querySelectorAll('.act.listen.on').forEach(b=>b.classList.remove('on'));
  if(on && btn) btn.classList.add('on');
}
function stopSpeaking(){ cur = null; if(synth) synth.cancel(); setSpeaking(false); }
function speak(text, btn){
  if(!synth){ toast('This browser cannot read replies aloud. Try Microsoft Edge or Google Chrome.'); return; }
  stopSpeaking();
  const u = new SpeechSynthesisUtterance(text);
  if(voice){ u.voice = voice; u.lang = voice.lang; } else { u.lang = 'en-US'; }
  u.rate = 0.97;
  cur = u;
  u.onstart = () => { if(cur===u) setSpeaking(true, btn); };
  u.onend = u.onerror = () => { if(cur===u){ cur = null; setSpeaking(false); } };
  synth.speak(u);
}
function setAuto(v){
  autoSpeak = v; store.set('autoSpeak', v?'1':'0');
  $('#autoBtn').setAttribute('aria-pressed', v);
  $('#autoLabel').textContent = 'Voice replies ' + (v ? 'on' : 'off');
  if(!v) stopSpeaking();
}
setAuto(store.get('autoSpeak') !== '0');
$('#autoBtn').onclick = () => setAuto(!autoSpeak);
$('#stopBtn').onclick = stopSpeaking;
document.addEventListener('keydown', e => { if(e.key==='Escape') stopSpeaking(); });

/* voice input */
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
let rec = null, listening = false;
function setListening(on){
  listening = on;
  $('#micBtn').classList.toggle('on', on);
  $('#composer').classList.toggle('listening', on);
  $('#eq').hidden = !on;
  input.placeholder = on ? 'Listening… speak now' : 'Type how you’re feeling, or use the microphone';
}
function toggleMic(){
  if(!SR){ toast('Voice input works in Microsoft Edge or Google Chrome.'); return; }
  if(listening){ rec.stop(); return; }
  stopSpeaking();
  rec = new SR(); rec.lang = 'en-IN'; rec.interimResults = true; rec.continuous = false;
  let finalText = '';
  rec.onstart = () => setListening(true);
  rec.onresult = e => {
    let interim = '';
    for(let i=e.resultIndex; i<e.results.length; i++){
      const t = e.results[i][0].transcript;
      if(e.results[i].isFinal) finalText += t; else interim += t;
    }
    input.value = (finalText + interim).trim(); autosize();
  };
  rec.onerror = e => {
    const m = {'not-allowed':'Microphone access is blocked. Allow it in the address bar, then try again.',
               'no-speech':'I didn’t hear anything. Press the microphone and try again.',
               'audio-capture':'No microphone was found on this device.',
               'network':'Voice input needs an internet connection.'};
    if(e.error !== 'aborted') toast(m[e.error] || ('Voice input stopped: ' + e.error));
  };
  rec.onend = () => { setListening(false); if(finalText.trim()){ voiceTurn = true; send(); } };
  try{ rec.start(); }catch(err){ setListening(false); }
}
$('#micBtn').onclick = toggleMic;

/* messages */
function removeHero(){ const h = $('#hero'); if(h) h.remove(); }
function col(){
  let c = feed.querySelector('.col');
  if(!c){ c = document.createElement('div'); c.className = 'col'; feed.append(c); }
  return c;
}
function scrollDown(){ feed.scrollTop = feed.scrollHeight; }
function addUser(text, t){
  const row = document.createElement('div'); row.className = 'msg user';
  row.innerHTML = '<div class="body"><div class="bubble"></div><div class="meta"><span class="time"></span></div></div>';
  row.querySelector('.bubble').textContent = text;
  row.querySelector('.time').textContent = fmtTime(t);
  col().append(row); scrollDown(); return row;
}
function addBot(text, t, isErr){
  const row = document.createElement('div'); row.className = 'msg bot' + (isErr ? ' err' : '');
  row.innerHTML = '<div class="av">'+svg('heart',17)+'</div><div class="body"><div class="txt"></div><div class="meta"><span class="time"></span>' +
    '<button class="act listen" title="Listen to this reply">'+svg('volume',15)+'Listen</button>' +
    '<button class="act copy" title="Copy this reply">'+svg('copy',15)+'Copy</button></div></div>';
  row.querySelector('.txt').textContent = text;
  row.querySelector('.time').textContent = fmtTime(t);
  const lb = row.querySelector('.listen');
  lb.onclick = () => { if(lb.classList.contains('on')) stopSpeaking(); else speak(text, lb); };
  row.querySelector('.copy').onclick = async () => {
    try{ await navigator.clipboard.writeText(text); toast('Copied to clipboard'); }catch(e){ toast('Could not copy'); }
  };
  col().append(row); scrollDown(); return row;
}
function addTyping(){
  const row = document.createElement('div'); row.className = 'msg bot';
  row.innerHTML = '<div class="av">'+svg('heart',17)+'</div><div class="body"><div class="typing"><i></i><i></i><i></i></div></div>';
  col().append(row); scrollDown(); return row;
}
const STARTERS = [
  'I failed my exam today and I feel really down about it',
  'I just got my first job offer and I’m so excited',
  'I miss my family a lot and I feel lonely',
  'I’m nervous about my interview tomorrow'
];
function showHero(){
  feed.innerHTML = '';
  const h = document.createElement('div'); h.className = 'hero'; h.id = 'hero';
  h.innerHTML = '<div class="mark big">'+svg('heart',28)+'</div><h1>How are you feeling today?</h1>' +
    '<p>Share what’s on your mind. You can type or use the microphone, and I can read my replies aloud.</p><div class="starters"></div>';
  STARTERS.forEach(s => { const b = document.createElement('button'); b.className='starter'; b.textContent=s; b.onclick=()=>send(s); h.querySelector('.starters').append(b); });
  feed.append(h);
}

/* history */
async function loadList(){
  const items = await api('/api/chats');
  const box = $('#list'); box.innerHTML = '';
  if(!items.length){ box.innerHTML = '<div class="empty-list">Your conversations will appear here.</div>'; return; }
  items.forEach(c => {
    const d = document.createElement('div'); d.className = 'item' + (c.id===currentId ? ' active' : ''); d.tabIndex = 0; d.setAttribute('role','button');
    const t = document.createElement('span'); t.textContent = c.title;
    const x = document.createElement('button'); x.innerHTML = svg('x',15); x.title = 'Delete chat'; x.setAttribute('aria-label','Delete chat');
    d.onclick = () => openChat(c.id);
    d.onkeydown = e => { if(e.key==='Enter') openChat(c.id); };
    x.onclick = async e => { e.stopPropagation(); await fetch('/api/chats/'+c.id, {method:'DELETE'}); if(c.id===currentId) newChat(); loadList(); };
    d.append(t, x); box.append(d);
  });
}
async function openChat(id){
  stopSpeaking();
  const chat = await api('/api/chats/'+id);
  currentId = id; feed.innerHTML = '';
  chat.messages.forEach(m => m.role==='user' ? addUser(m.content, m.t) : addBot(m.content, m.t));
  $('#chatTitle').textContent = chat.title; closeSide(); loadList();
}
function newChat(){ stopSpeaking(); currentId = null; $('#chatTitle').textContent = 'New conversation'; showHero(); closeSide(); loadList(); input.focus(); }
$('#newBtn').onclick = newChat;
$('#clearAll').onclick = async () => {
  if(!confirm('Delete all saved chats? This cannot be undone.')) return;
  await fetch('/api/chats', {method:'DELETE'}); newChat();
};

/* sending */
async function send(textArg){
  if(busy) return;
  const fromVoice = voiceTurn; voiceTurn = false;
  const text = (typeof textArg === 'string' ? textArg : input.value).trim();
  if(!text) return;
  input.value = ''; autosize(); stopSpeaking(); removeHero();
  addUser(text, Date.now()/1000);
  busy = true; sendBtn.disabled = true;
  const typing = addTyping();
  try{
    const r = await api('/api/chat', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({chat_id: currentId, message: text})});
    typing.remove();
    const row = addBot(r.reply, r.t);
    currentId = r.chat_id; $('#chatTitle').textContent = r.title; loadList();
    if(autoSpeak || fromVoice) speak(r.reply, row.querySelector('.listen'));
  }catch(e){
    typing.remove();
    addBot('I couldn’t get a reply. Check that app.py is still running in the terminal, then try again.', null, true);
  }
  busy = false; sendBtn.disabled = false; input.focus();
}
sendBtn.onclick = () => send();
function autosize(){ input.style.height = 'auto'; input.style.height = Math.min(input.scrollHeight, 140) + 'px'; }
input.addEventListener('input', autosize);
input.addEventListener('keydown', e => { if(e.key==='Enter' && !e.shiftKey){ e.preventDefault(); send(); } });

/* mobile sidebar */
function closeSide(){ $('#side').classList.remove('open'); $('#scrim').classList.remove('open'); }
$('#menuBtn').onclick = () => { $('#side').classList.add('open'); $('#scrim').classList.add('open'); };
$('#scrim').onclick = closeSide;

showHero(); loadList().catch(()=>{});
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False))

    def do_GET(self):
        if self.path == "/":
            return self._send(200, PAGE.replace("__MODEL__", BASE_NAME), "text/html")
        if self.path == "/favicon.ico":
            return self._send(204, "")
        if self.path == "/api/chats":
            db = load_db()
            items = [{"id": k, "title": v["title"], "updated": v["updated"]} for k, v in db.items()]
            items.sort(key=lambda x: -x["updated"])
            return self._json(200, items)
        if self.path.startswith("/api/chats/"):
            cid = self.path.rsplit("/", 1)[1]
            db = load_db()
            if cid in db:
                return self._json(200, db[cid])
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/chat":
            return self._json(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(n) or b"{}")
        msg = (data.get("message") or "").strip()
        if not msg:
            return self._json(400, {"error": "empty message"})
        with lock:
            db = load_db()
            cid = data.get("chat_id")
            if cid not in db:
                cid = uuid.uuid4().hex[:10]
                db[cid] = {"title": msg[:40], "updated": time.time(), "messages": []}
            chat = db[cid]
            chat["messages"].append({"role": "user", "content": msg, "t": time.time()})
            reply = generate_reply(chat["messages"])
            t = time.time()
            chat["messages"].append({"role": "bot", "content": reply, "t": t})
            chat["updated"] = t
            save_db(db)
        self._json(200, {"chat_id": cid, "reply": reply, "title": chat["title"], "t": t})

    def do_DELETE(self):
        if self.path == "/api/chats":
            with lock:
                save_db({})
            return self._json(200, {"ok": True})
        if self.path.startswith("/api/chats/"):
            cid = self.path.rsplit("/", 1)[1]
            with lock:
                db = load_db()
                db.pop(cid, None)
                save_db(db)
            return self._json(200, {"ok": True})
        self._json(404, {"error": "not found"})


if __name__ == "__main__":
    load_model()
    url = f"http://localhost:{PORT}"
    print(f"EmpathyBot running at {url}  (Ctrl+C to stop)")
    webbrowser.open(url)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()