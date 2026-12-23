import json
import random
import re

TYPES = ["rewrite_edit", "format_convert", "extraction", "list_transform",
         "chat", "code_write", "summarize", "story"]


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 20]


def words(text, n):
    return " ".join(text.split()[:n])


FIRST = ["Ava", "Liam", "Noah", "Mia", "Zoe", "Omar", "Ivan", "Lena", "Ravi", "Sara", "Tomas", "Yuki", "Elif", "Kofi",
         "Nina", "Marco", "Aisha", "Jonas", "Priya", "Diego", "Hana", "Felix", "Amara", "Oskar"]
LAST = ["Ng", "Patel", "Garcia", "Kim", "Novak", "Silva", "Okafor", "Berg", "Rossi", "Haddad", "Moreau", "Tanaka",
        "Kowalski", "Mensah", "Larsen", "Costa", "Ivanova", "Dubois", "Sato", "Reyes"]
CITY = ["Lisbon", "Austin", "Nairobi", "Osaka", "Lyon", "Quito", "Perth", "Tallinn", "Pune", "Leeds", "Denver", "Hanoi",
        "Bergen", "Cusco", "Accra", "Graz", "Recife", "Busan", "Utrecht", "Tucson"]


def _records(rng):
    out = []
    for _ in range(rng.randint(4, 9)):
        f, l = rng.choice(FIRST), rng.choice(LAST)
        out.append({"id": rng.randint(1000, 9999), "name": f"{f} {l}", "city": rng.choice(CITY),
                    "age": rng.randint(19, 80), "email": f"{f.lower()}.{l.lower()}@example.com",
                    "active": rng.random() < 0.5})
    return out


def make_prompt(kind, rng, pools):
    if kind == "rewrite_edit":
        code = "\n\n\n".join(rng.sample(pools["code_files"], rng.randint(1, 3)))
        names = sorted(set(re.findall(r"\bdef (\w+)", code)) | set(re.findall(r"^\s*(\w+)\s*=", code, re.M)))
        names = [n for n in names if len(n) > 2]
        r = rng.random()
        if names and r < 0.6:
            n = rng.choice(names)
            task = f"Rename `{n}` to `{n}_{rng.choice(['v2', 'new', 'impl', 'fn'])}` everywhere in this code."
        elif r < 0.8:
            task = "Add a one-line docstring to every function in this code."
        else:
            task = "Add the comment `# reviewed` as the first line of this code."
        return f"{task} Output the complete updated code and nothing else.\n\n```python\n{code}\n```"
    if kind == "format_convert":
        recs = _records(rng)
        mode = rng.choice(["json2yaml", "json2csv", "csv2json", "json2md"])
        if mode == "csv2json":
            keys = list(recs[0])
            csv = "\n".join([",".join(keys)] + [",".join(str(r[k]) for k in keys) for r in recs])
            return f"Convert this CSV to a JSON array of objects. Output only the JSON.\n\n{csv}"
        fmt = {"json2yaml": "YAML", "json2csv": "CSV with a header row", "json2md": "a Markdown table"}[mode]
        return f"Convert this JSON to {fmt}. Output only the result.\n\n{json.dumps(recs, indent=2)}"
    if kind == "extraction":
        art = words(rng.choice(pools["articles"]), 450)
        sents = sentences(art)
        counts = {}
        for w in re.findall(r"\b[a-z]{5,}\b", art):
            counts[w] = counts.get(w, 0) + 1
        cands = sorted(w for w in counts if 2 <= sum(w in s for s in sents) <= 5)
        if cands:
            w = rng.choice(cands)
            return (f"Copy, word for word, every sentence in the text below that contains the word \"{w}\". "
                    f"One sentence per line, nothing else.\n\n{art}")
        return f"Copy the first three sentences of this text word for word, nothing else.\n\n{art}"
    if kind == "list_transform":
        pool = sorted({w for w in re.findall(r"\b[A-Za-z]{4,12}\b", rng.choice(pools["articles"]))})
        rng.shuffle(pool)
        k = rng.randint(10, 25)
        items = [f"{a} {b}" if rng.random() < 0.4 else a for a, b in zip(pool[:k], pool[k:] + pool)]
        op = rng.choice(["sort them alphabetically", "reverse their order", "convert each to upper case",
                         "number them starting at 1", "wrap each in double quotes"])
        lst = "\n".join(items)
        return (f"Here is a list, one item per line. {op[0].upper() + op[1:]}. "
                f"Output only the resulting list, one item per line.\n\n{lst}")
    if kind == "chat":
        return rng.choice(pools["chat"])
    if kind == "code_write":
        return rng.choice(pools["code_tasks"]) + " Write it in Python."
    if kind == "summarize":
        return f"Summarize this news article in one paragraph.\n\n{words(rng.choice(pools['articles']), 500)}"
    if kind == "story":
        return f"Write a short story for children that begins with this sentence: \"{rng.choice(pools['story_openings'])}\""
    raise ValueError(kind)


def make_prompts(pools, n_per_type, seed, exclude=(), allow_repeats=False):
    rng = random.Random(seed)
    out, seen = [], set(exclude)
    for ti, kind in enumerate(TYPES):
        got, tries = 0, 0
        while got < n_per_type:
            tries += 1
            if tries > 200 * n_per_type:
                raise RuntimeError(f"cannot make {n_per_type} distinct {kind} prompts")
            p = make_prompt(kind, rng, pools)
            if p in seen and not allow_repeats:
                continue
            seen.add(p)
            out.append((ti, p))
            got += 1
    return out


MAX_PROMPT_TOKENS = 768
CONTINUATION_TOKENS = 192


def chat_ids(tokenizer, text):
    w = text.split(" ")
    while True:
        ids = tokenizer.apply_chat_template([{"role": "user", "content": " ".join(w)}], tokenize=True,
                                            add_generation_prompt=True, enable_thinking=False)
        if len(ids) <= MAX_PROMPT_TOKENS:
            return ids
        w = w[:int(len(w) * MAX_PROMPT_TOKENS / len(ids) * 0.97)]
