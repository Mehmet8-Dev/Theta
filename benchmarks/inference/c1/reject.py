"""Exercise the real pinned profile with one fault at a time."""
from pathlib import Path
import subprocess
import sys
import tempfile

binary, model, logits = sys.argv[1:]
data = Path(model).read_bytes()
tensor = data.index(b"token_embd.weight") + len(b"token_embd.weight")
arch = data.index(b"general.architecture") + len(b"general.architecture") + 12
bos = data.index(b"tokenizer.ggml.bos_token_id") + len(b"tokenizer.ggml.bos_token_id") + 4


def flip(position):
    corrupted = bytearray(data)
    corrupted[position] ^= 1
    return corrupted


def reject(path, reference, reason, token="1"):
    p = subprocess.run([binary, path, reference, token], capture_output=True, text=True, timeout=10)
    if p.returncode == 0 or reason not in p.stderr:
        raise RuntimeError((reason, p.stderr))


with tempfile.TemporaryDirectory() as root:
    bad = Path(root) / "bad.gguf"
    for payload, reason in [
        (data[:-1], "file length"), (flip(arch), "unsupported general.architecture"),
        (flip(bos), "invalid tokenizer.ggml.bos_token_id"),
        (flip(tensor+4), "invalid shape"), (flip(tensor+20), "expected F32"),
        (flip(tensor+24), "invalid tensor offset"), (flip(-1), "SHA-256 mismatch"),
    ]:
        bad.write_bytes(payload)
        reject(bad, logits, reason)
    reject(model, logits, "invalid C1 token sequence", "512")
    bad.write_text("0\n")
    reject(model, bad, "wrong logits length")
    bad.write_text("NaN\n"*512)
    reject(model, bad, "logit 0")
    print("10 rejection checks passed")
