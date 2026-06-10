import json
import os
from collections import Counter
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset

FIM_PREFIX_TOKEN = "<|fim_prefix|>"
FIM_SUFFIX_TOKEN = "<|fim_suffix|>"
FIM_MIDDLE_TOKEN = "<|fim_middle|>"
FIM_PAD_TOKEN = "<|fim_pad|>"
ENDOFTEXT_TOKEN = "<|endoftext|>"


class JsonlTextDataset(Dataset):
    """Read JSONL samples with a non-empty ``text`` field."""

    def __init__(self, path: str):
        self.samples: List[str] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                text = obj.get("text", "")
                if text:
                    self.samples.append(text)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> str:
        return self.samples[idx]


class FIMCollator:
    """Tokenize mixed FIM/causal samples and mask loss to the FIM middle span."""

    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.fim_middle_id: Optional[int] = self._get_special_token_id(FIM_MIDDLE_TOKEN)
        if self.fim_middle_id is None:
            ids = tokenizer(FIM_MIDDLE_TOKEN, add_special_tokens=False)["input_ids"]
            self.fim_middle_id = ids[0] if len(ids) == 1 else None

    def _get_special_token_id(self, token_str: str) -> Optional[int]:
        token_id = self.tokenizer.convert_tokens_to_ids(token_str)
        unk_token_id = self.tokenizer.unk_token_id
        if token_id is None or token_id == unk_token_id:
            return None
        return int(token_id)

    def _build_loss_mask_for_row(
        self,
        input_ids_row: torch.Tensor,
        attention_row: torch.Tensor,
        is_fim: bool,
    ) -> torch.Tensor:
        seq_len = input_ids_row.shape[0]

        if not is_fim or self.fim_middle_id is None:
            mask = attention_row.clone()
            mask[-1] = 0.0
            return mask

        middle_positions = (input_ids_row == self.fim_middle_id).nonzero(as_tuple=False)
        if middle_positions.numel() == 0:
            return torch.zeros(seq_len, dtype=attention_row.dtype)

        middle_pos = int(middle_positions[0].item())
        mask = torch.zeros(seq_len, dtype=attention_row.dtype)
        if middle_pos + 1 < seq_len:
            mask[middle_pos + 1 :] = attention_row[middle_pos + 1 :]
        mask[-1] = 0.0
        return mask

    def _is_fim_text(self, text: str) -> bool:
        return FIM_PREFIX_TOKEN in text and FIM_MIDDLE_TOKEN in text

    def __call__(self, batch_texts: List[str]) -> Dict[str, torch.Tensor]:
        fim_flags = [self._is_fim_text(text) for text in batch_texts]
        enc = self.tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=False,
        )

        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"].float()

        if self.tokenizer.eos_token_id is not None:
            eos = torch.full((input_ids.shape[0], 1), self.tokenizer.eos_token_id, dtype=input_ids.dtype)
            eos_mask = torch.ones((input_ids.shape[0], 1), dtype=attention_mask.dtype)
            input_ids = torch.cat([input_ids, eos], dim=1)
            attention_mask = torch.cat([attention_mask, eos_mask], dim=1)
            if input_ids.shape[1] > self.max_length:
                input_ids = input_ids[:, : self.max_length]
                attention_mask = attention_mask[:, : self.max_length]

        loss_mask = torch.zeros_like(attention_mask)
        for idx in range(input_ids.shape[0]):
            loss_mask[idx] = self._build_loss_mask_for_row(
                input_ids[idx],
                attention_mask[idx],
                fim_flags[idx],
            )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "loss_mask": loss_mask,
        }


class CausalCollator:
    """Tokenize causal samples and mask the final position."""

    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch_texts: List[str]) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=False,
        )
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"].float()

        if self.tokenizer.eos_token_id is not None:
            eos = torch.full((input_ids.shape[0], 1), self.tokenizer.eos_token_id, dtype=input_ids.dtype)
            eos_mask = torch.ones((attention_mask.shape[0], 1), dtype=attention_mask.dtype)
            input_ids = torch.cat([input_ids, eos], dim=1)
            attention_mask = torch.cat([attention_mask, eos_mask], dim=1)
            if input_ids.shape[1] > self.max_length:
                input_ids = input_ids[:, : self.max_length]
                attention_mask = attention_mask[:, : self.max_length]

        loss_mask = attention_mask.clone()
        loss_mask[:, -1] = 0.0

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "loss_mask": loss_mask,
        }


def _shift_left_with_zero(tensor: torch.Tensor) -> torch.Tensor:
    zero_tail = torch.zeros_like(tensor[:, -1:])
    return torch.cat((tensor[:, 1:], zero_tail), dim=1)


def build_draft_vocab_mapping(
    dataset: Dataset,
    collator,
    vocab_size: int,
    draft_vocab_size: int,
    tokenizer,
    cache_path: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    if draft_vocab_size >= vocab_size:
        kept = torch.arange(vocab_size, dtype=torch.long)
        return {"kept_token_ids": kept}

    excluded_context_tokens = {
        int(token_id)
        for token_id in [
            tokenizer.convert_tokens_to_ids(FIM_PREFIX_TOKEN),
            tokenizer.convert_tokens_to_ids(FIM_SUFFIX_TOKEN),
            tokenizer.convert_tokens_to_ids(FIM_MIDDLE_TOKEN),
            tokenizer.convert_tokens_to_ids(FIM_PAD_TOKEN),
        ]
        if token_id is not None and 0 <= token_id < vocab_size
    }

    if cache_path is not None and os.path.isfile(cache_path):
        cache = torch.load(cache_path, map_location="cpu")
        kept = cache.get("kept_token_ids")
        if kept is not None and int(kept.numel()) == draft_vocab_size:
            kept = kept.long()
            excluded = torch.tensor(sorted(excluded_context_tokens), dtype=torch.long)
            if not bool(torch.isin(kept, excluded).any().item()):
                return {"kept_token_ids": kept}

    token_counter = Counter()
    required_tokens = set()
    for token_id in [tokenizer.eos_token_id, tokenizer.pad_token_id, tokenizer.bos_token_id]:
        if token_id is not None and 0 <= token_id < vocab_size:
            required_tokens.add(int(token_id))

    for idx in range(len(dataset)):
        sample = dataset[idx]
        batch = collator([sample])
        input_ids = batch["input_ids"][0]
        loss_mask = batch["loss_mask"][0] > 0
        if loss_mask.any():
            target_ids = _shift_left_with_zero(input_ids.unsqueeze(0))[0]
            for token_id in target_ids[loss_mask].tolist():
                token_counter[int(token_id)] += 1

    kept_token_ids: List[int] = []
    for token_id in sorted(required_tokens):
        kept_token_ids.append(token_id)

    for token_id, _ in token_counter.most_common():
        if token_id in required_tokens:
            continue
        kept_token_ids.append(int(token_id))
        if len(kept_token_ids) >= draft_vocab_size:
            break

    if len(kept_token_ids) < draft_vocab_size:
        for token_id in range(vocab_size):
            if token_id in required_tokens or token_counter.get(token_id, 0) > 0:
                continue
            kept_token_ids.append(token_id)
            if len(kept_token_ids) >= draft_vocab_size:
                break

    kept = torch.tensor(sorted(kept_token_ids[:draft_vocab_size]), dtype=torch.long)
    result = {"kept_token_ids": kept}
    if cache_path is not None:
        torch.save(result, cache_path)
    return result


__all__ = [
    "JsonlTextDataset",
    "FIMCollator",
    "CausalCollator",
    "build_draft_vocab_mapping",
]
