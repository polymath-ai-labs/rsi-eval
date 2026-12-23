import json


def _byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class TokenBytes:
    def __init__(self, tokenizer_json: str):
        with open(tokenizer_json, encoding="utf-8") as f:
            tj = json.load(f)
        dec = _byte_decoder()
        vocab = tj["model"]["vocab"]
        n = max(vocab.values()) + 1
        for t in tj.get("added_tokens", []):
            n = max(n, t["id"] + 1)
        self.bytes = [b""] * max(n, 50288)
        for s, i in vocab.items():
            self.bytes[i] = bytes(dec[c] for c in s)
        for t in tj.get("added_tokens", []):
            self.bytes[t["id"]] = b"" if t.get("special") else t["content"].encode("utf-8")
