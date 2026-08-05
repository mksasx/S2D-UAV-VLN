from __future__ import annotations

import hashlib
import re

import torch

TOKEN_PATTERN = re.compile(r"[\w'-]+|[^\w\s]", re.UNICODE)


class HashTokenizer:
    """Deterministic dependency-free tokenizer for lightweight and prompt encoders."""

    PAD = 0
    UNK = 1
    BOS = 2
    EOS = 3

    def __init__(self, vocab_size: int, max_length: int) -> None:
        if vocab_size < 16:
            raise ValueError("vocab_size must be at least 16")
        self.vocab_size = vocab_size
        self.max_length = max_length

    def token_id(self, token: str) -> int:
        digest = hashlib.blake2b(token.lower().encode("utf-8"), digest_size=8).digest()
        return 4 + int.from_bytes(digest, "little") % (self.vocab_size - 4)

    def encode(self, text: str) -> list[int]:
        tokens = [self.BOS]
        tokens.extend(self.token_id(token) for token in TOKEN_PATTERN.findall(text))
        tokens.append(self.EOS)
        return tokens[: self.max_length]

    def batch_encode(
        self, texts: list[str], device: torch.device | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = [self.encode(text) for text in texts]
        width = max((len(item) for item in encoded), default=1)
        ids = torch.full((len(texts), width), self.PAD, dtype=torch.long, device=device)
        mask = torch.zeros((len(texts), width), dtype=torch.bool, device=device)
        for row, item in enumerate(encoded):
            ids[row, : len(item)] = torch.tensor(item, dtype=torch.long, device=device)
            mask[row, : len(item)] = True
        return ids, mask
