from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TokenCacheLedger:
    token_ids: list[int]
    cache_length: int

    def __post_init__(self) -> None:
        if len(self.token_ids) != self.cache_length:
            raise ValueError(
                f"token/cache boundary mismatch: {len(self.token_ids)} != {self.cache_length}"
            )

    @property
    def processed_count(self) -> int:
        return len(self.token_ids)

    def repair_count(self, suffix_length: int) -> int:
        if suffix_length not in (0, 32, 128):
            raise ValueError("suffix repair must be 0, 32, or 128")
        return max(1, min(suffix_length, self.processed_count))
