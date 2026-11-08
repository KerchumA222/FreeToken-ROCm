"""24-question sanity probe for routing-bias settings: arithmetic, facts, code and string tasks, greedy, thinking off.

Usage: python benchmarks/dsv41_qa.py PORT
"""
import json, re, sys, time, urllib.request
QA = [
    ("What is 17 * 23? Answer with just the number.", r"\b391\b"),
    ("What is 1234 + 5678? Answer with just the number.", r"\b6912\b"),
    ("What is 2 to the power of 12? Answer with just the number.", r"\b4096\b"),
    ("A train travels 180 km in 2.5 hours. What is its average speed in km/h? Answer with just the number.", r"\b72\b"),
    ("If x + 7 = 19, what is x? Answer with just the number.", r"\b12\b"),
    ("How many days are in a leap year? Answer with just the number.", r"\b366\b"),
    ("What is the capital of Australia? Answer in one word.", r"Canberra"),
    ("What is the chemical symbol for gold? Answer with just the symbol.", r"\bAu\b"),
    ("Who wrote 'Pride and Prejudice'? Answer with just the name.", r"Austen"),
    ("What is the largest planet in our solar system? Answer in one word.", r"Jupiter"),
    ("In what year did the first human land on the Moon? Answer with just the year.", r"1969"),
    ("What is the boiling point of water at sea level in Celsius? Answer with just the number.", r"\b100\b"),
    ("What does this Python print? `print(len([x for x in range(10) if x % 3 == 0]))` Answer with just the output.", r"\b4\b"),
    ("What does this Python print? `print('-'.join(sorted('cab')))` Answer with just the output.", r"a-b-c"),
    ("What does this C# expression evaluate to? `new[] {3, 1, 2}.Max()` Answer with just the value.", r"\b3\b"),
    ("What does this JavaScript print? `console.log(typeof null)` Answer with just the output.", r"\bobject\b"),
    ("What HTTP status code means 'Not Found'? Answer with just the number.", r"\b404\b"),
    ("Which git command creates a new branch named feature and switches to it in one step? Answer with just the command.", r"git (checkout -b|switch -c) feature"),
    ("Which dotnet CLI command lists outdated NuGet packages? Answer with just the command.", r"dotnet list( \S+)? package --outdated"),
    ("What keyword declares an asynchronous method in C#? Answer with just the keyword.", r"\basync\b"),
    ("Reverse the string 'stressed'. Answer with just the result.", r"\bdesserts\b"),
    ("Spell the word 'necessary' backwards. Answer with just the result.", r"\byrassecen\b"),
    ("List the first five prime numbers separated by commas, nothing else.", r"2,\s*3,\s*5,\s*7,\s*11"),
    ("Convert 255 to hexadecimal. Answer with just the value.", r"(0x)?[fF]{2}\b"),
]
out = []
for q, pat in QA:
    body = {"model": "x", "messages": [{"role": "user", "content": q}], "max_tokens": 48, "temperature": 0,
            "chat_template_kwargs": {"thinking": False}}
    req = urllib.request.Request("http://127.0.0.1:" + sys.argv[1] + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    a = json.load(urllib.request.urlopen(req, timeout=1800))["choices"][0]["message"]["content"]
    out.append({"q": q, "a": a, "ok": bool(re.search(pat, a))})
print("QA score", sum(o["ok"] for o in out), "/", len(out)); print("missed:", [(o["q"][:50], o["a"][:40]) for o in out if not o["ok"]])
