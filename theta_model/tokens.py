"""Literal-prompt SentencePiece BPE and GPT-2 byte BPE for Theta."""

import re

from .gguf import check


class Tokenizer:
    def __init__(self, meta):
        self.mode = meta["tokenizer.ggml.model"]
        self.tokens = meta["tokenizer.ggml.tokens"]
        self.bos = meta.get("tokenizer.ggml.bos_token_id", 1)
        self.add_bos = meta.get("tokenizer.ggml.add_bos_token", self.mode == "llama")
        self.prefix = meta.get("tokenizer.ggml.add_space_prefix", True)
        types = meta.get("tokenizer.ggml.token_type", [1] * len(self.tokens))
        check(len(types) == len(self.tokens), "Bad token types")
        self.vocab = {s: i for i, s in enumerate(self.tokens) if types[i] == 1}
        if self.mode == "llama":
            self.scores = meta["tokenizer.ggml.scores"]
            check(len(self.scores) == len(self.tokens), "Bad scores")
            self.fallback = {s: i for i, s in enumerate(self.tokens) if types[i] == 6}
        elif self.mode == "gpt2":
            check(
                meta.get("tokenizer.ggml.pre", "gpt-2") in ("smollm", "gpt-2", "gpt2", "default"),
                "Unsupported pre-tokenizer",
            )
            visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
            missing = [v for v in range(256) if v not in visible]
            self.alphabet = {v: chr(v) for v in visible}
            self.alphabet.update({v: chr(256 + i) for i, v in enumerate(missing)})
            self.reverse = {v: k for k, v in self.alphabet.items()}
            self.merges = {
                tuple(s.split(" ", 1)): i for i, s in enumerate(meta["tokenizer.ggml.merges"])
            }
        else:
            raise ValueError("Unsupported tokenizer " + self.mode)

    def merge(self, pieces):
        while len(pieces) > 1:
            best = None
            for i, (a, b) in enumerate(zip(pieces, pieces[1:])):
                if self.mode == "gpt2":
                    score = self.merges.get((a, b))
                else:
                    token = self.vocab.get(a + b)
                    score = -self.scores[token] if token is not None else None
                if score is not None and (best is None or score < best[0]):
                    best = score, i
            if best is None:
                break
            i = best[1]
            pieces[i : i + 2] = [pieces[i] + pieces[i + 1]]
        for s in pieces:
            if s in self.vocab:
                yield self.vocab[s]
            elif self.mode == "llama":
                for b in s.encode():
                    yield self.fallback[f"<0x{b:02X}>"]
            else:
                raise ValueError("Invalid byte vocabulary")

    def encode(self, text):
        check(len(text.encode()) <= 8192, "Prompt too long")
        ids = [self.bos] if self.add_bos else []
        if self.mode == "llama":
            if text:
                ids.extend(self.merge(list(("▁" if self.prefix else "") + text.replace(" ", "▁"))))
        else:
            for word in re.findall(
                r"'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+", text
            ):
                ids.extend(self.merge([self.alphabet[b] for b in word.encode()]))
        check(ids, "Empty input")
        return ids

    def decode(self, ids):
        raw = bytearray()
        for i in ids:
            s = self.tokens[i]
            if self.mode == "gpt2":
                raw.extend(self.reverse[c] for c in s)
            elif s in self.fallback:
                raw.append(int(s[3:5], 16))
            else:
                raw.extend(s.replace("▁", " ").encode())
        return raw.decode(errors="replace")
