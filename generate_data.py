"""
Generate the tool-calling dataset for LoRA fine-tuning (mlx_lm `tools` format).

WHAT WE'RE TEACHING: given a user request, emit ONE clean tool call
  {"name": ..., "arguments": {...}}  -- and for chit-chat, emit NO tool call (reply normally).

DESIGN DECISIONS (defensible in an interview):
  1. THREE tools with typed args: get_weather(city), set_reminder(time, task), web_search(query).
  2. ~15% "no-tool" examples (greetings, math, opinions) so the model learns WHEN NOT to call —
     a model that calls a tool for "hello" is useless. This is the hardest, most valuable part.
  3. HEAVY phrasing variety per intent, so it learns the intent, not a template.
  4. TEST ENTITIES ARE DISJOINT FROM TRAIN (different cities/queries/tasks). If test reused
     training entities, a high score could be memorization, not skill. This keeps the metric honest.

Run:  ~/Work/ondevice-bench/.venv/bin/python generate_data.py
"""

import json, random, os

random.seed(7)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)

# ---- the tool schema: identical in every example (the model always sees these 3 tools) ----
TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Get the current weather for a city.",
        "parameters": {"type": "object",
            "properties": {"city": {"type": "string", "description": "City name, e.g. Tokyo"}},
            "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "set_reminder", "description": "Set a reminder at a given time.",
        "parameters": {"type": "object",
            "properties": {"time": {"type": "string", "description": "When, e.g. 7am, tomorrow 3pm"},
                           "task": {"type": "string", "description": "What to be reminded of"}},
            "required": ["time", "task"]}}},
    {"type": "function", "function": {
        "name": "web_search", "description": "Search the web for a query.",
        "parameters": {"type": "object",
            "properties": {"query": {"type": "string", "description": "The search query"}},
            "required": ["query"]}}},
]

# ---- entity pools, SPLIT so test never reuses a training entity ----
CITIES_TRAIN = ["Tokyo", "Paris", "Mumbai", "Berlin", "Cairo", "Oslo", "Lima", "Seoul",
                "Nairobi", "Toronto", "Madrid", "Jakarta", "Bogota", "Athens"]
CITIES_TEST  = ["Helsinki", "Manila", "Denver", "Lisbon", "Hanoi"]

SEARCH_TRAIN = ["best noise-cancelling headphones", "how to sharpen a knife", "python list comprehension",
                "tallest building in the world", "why is the sky blue", "cheap flights to Goa",
                "how does RLHF work", "history of the espresso machine"]
SEARCH_TEST  = ["how to fix a bike puncture", "who invented the transistor", "best hiking trails near Pune"]

REM_TRAIN = [("7am", "take my medicine"), ("tomorrow 3pm", "call the dentist"),
             ("Friday", "submit the report"), ("in 20 minutes", "check the oven"),
             ("8pm", "water the plants"), ("Monday 9am", "join the standup")]
REM_TEST  = [("6:30am", "catch the train"), ("next Tuesday", "renew the passport")]

# ---- phrasing templates per intent (variety = learning the intent, not the words) ----
WEATHER_T = ["what's the weather in {}?", "is it raining in {} right now?", "temperature in {} today?",
             "how hot is it in {}", "will I need a jacket in {}?", "weather forecast for {} please",
             "{} weather?", "is it cold in {} at the moment"]
SEARCH_T  = ["search for {}", "look up {}", "can you google {}", "find info on {}",
             "I want to know about {}", "search the web: {}", "what does the internet say about {}"]
REM_T     = ["remind me to {1} at {0}", "set a reminder to {1} for {0}", "at {0}, remind me to {1}",
             "don't let me forget to {1} — {0}", "reminder: {1} ({0})"]

# ---- no-tool (chit-chat / things that need NO tool) ----
# SPLIT into disjoint train vs test pools. If test chit-chat reused training chit-chat,
# a high no-tool score would be memorization, not learned "when not to call a tool."
NOTOOL_TRAIN = [
    ("hi there!", "Hello! How can I help you today?"),
    ("thanks, that's great", "You're welcome!"),
    ("what's 12 times 4?", "12 times 4 is 48."),
    ("tell me a fun fact", "Honey never spoils — archaeologists have found edible honey in ancient tombs."),
    ("how are you?", "I'm doing well, thanks for asking! What can I do for you?"),
    ("who wrote Hamlet?", "Hamlet was written by William Shakespeare."),
    ("good morning", "Good morning! How can I help?"),
    ("what's the capital of France?", "The capital of France is Paris."),
    ("can you help me?", "Of course — what do you need help with?"),
    ("that's all for now", "Sounds good. Reach out anytime!"),
]
NOTOOL_TEST = [   # never seen in training — a real test of "don't call a tool"
    ("good evening", "Good evening! What can I do for you?"),
    ("what's 9 plus 6?", "9 plus 6 is 15."),
    ("who painted the Mona Lisa?", "The Mona Lisa was painted by Leonardo da Vinci."),
    ("thanks so much", "Happy to help!"),
    ("tell me something interesting", "Octopuses have three hearts and blue blood."),
]

def weather_ex(city):   return (random.choice(WEATHER_T).format(city), "get_weather", {"city": city})
def search_ex(q):       return (random.choice(SEARCH_T).format(q), "web_search", {"query": q})
def reminder_ex(t, tk): return (random.choice(REM_T).format(t, tk), "set_reminder", {"time": t, "task": tk})

def to_record(user, name=None, args=None, reply=None):
    """Build one mlx_lm `tools`-format line. Tool call if name given, else a plain reply."""
    if name:
        assistant = {"role": "assistant", "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": name, "arguments": json.dumps(args)}}]}
    else:
        assistant = {"role": "assistant", "content": reply}
    return {"messages": [{"role": "user", "content": user}, assistant], "tools": TOOLS}

def build(cities, searches, reminders, notool_pool, n_notool):
    rows = []
    for c in cities:      rows.append(to_record(*weather_ex(c)))
    for q in searches:    rows.append(to_record(*search_ex(q)))
    for t, tk in reminders: rows.append(to_record(*reminder_ex(t, tk)))
    for user, reply in random.sample(notool_pool, min(n_notool, len(notool_pool))):
        rows.append(to_record(user, reply=reply))
    random.shuffle(rows)
    return rows

# TRAIN: repeat entity pools a few times (varied phrasing each time) for ~120 examples
train = []
for _ in range(3):
    train += build(CITIES_TRAIN, SEARCH_TRAIN, REM_TRAIN, NOTOOL_TRAIN, n_notool=6)
valid = build(CITIES_TRAIN[:6], SEARCH_TRAIN[:3], REM_TRAIN[:2], NOTOOL_TRAIN, n_notool=3)
test  = build(CITIES_TEST, SEARCH_TEST, REM_TEST, NOTOOL_TEST, n_notool=5)  # DISJOINT entities AND chit-chat

for name, rows in [("train", train), ("valid", valid), ("test", test)]:
    with open(os.path.join(OUT, f"{name}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{name}.jsonl: {len(rows)} examples")

print(f"\nsample train line:\n{json.dumps(train[0], indent=None)[:300]}...")
print("\nTest entities AND chit-chat are disjoint from train. Note: same 3 tools and templates,")
print("so a high score shows slot-filling generalization to unseen values, not broad tool-use skill.")
