"""Load only verified local tokenizer resources. No automatic downloads."""

import json
from hashlib import sha256
from pathlib import Path

OLD = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
NEW = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
CONFIG = "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8"
EFFECTIVE = "a57b5c62cd5f242a06c632b82cc0b4f8239d08cc80fd9347fc1f629be977c6ca"


def checked(path, expected):
    value = Path(path).read_bytes()
    if sha256(value).hexdigest() != expected:
        raise ValueError(f"Digest mismatch for {Path(path).name}.")
    return value


def load_tokenizer(directory, model):
    from tokenizers import AddedToken, Tokenizer

    root = Path(directory)
    if model not in ("qwen3", "qwen35"):
        raise ValueError("Choose qwen3 or qwen35.")
    tok = Tokenizer.from_buffer(
        checked(root / "tokenizer.json", OLD if model == "qwen3" else NEW)
    )
    if model == "qwen35":
        cfg = json.loads(checked(root / "tokenizer_config.json", CONFIG))
        # Recreate the seven additional tokens registered by the text-only loader.
        decoder = cfg["added_tokens_decoder"]
        for key in sorted(decoder, key=int):
            entry = decoder[key]
            if tok.token_to_id(entry["content"]) is None:
                tok.add_special_tokens([AddedToken(**entry)])
        if sha256(tok.to_str().encode()).hexdigest() != EFFECTIVE:
            raise ValueError(
                "The effective tokenizer differs from the verified text backend."
            )
    if tok.padding is not None or tok.truncation is not None:
        raise ValueError("Unexpected tokenizer transforms.")
    return tok
