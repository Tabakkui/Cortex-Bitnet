"""TokenizerHF: Wrapper fuer HF-fast-Tokenizer (tokenizer.json) mit derselben
Schnittstelle wie gpu/tokenizer.py's Llama-3-Tokenizer.

Wird von engine.py per Checkpoint-Sidecar (<ckpt>.json -> "tokenizer_path")
aktiviert, z.B. fuer Falcon3-10B-1.58bit (vocab 131072, eos=<|endoftext|>=11,
pad=<|pad|>=2023, kein BOS).
"""
from typing import Collection, List, Literal, Sequence, Union, AbstractSet


class TokenizerHF:
    def __init__(self, model_path: str):
        from tokenizers import Tokenizer as _FastTok
        self.model = _FastTok.from_file(model_path)
        vocab = self.model.get_vocab()
        self.n_words: int = len(vocab)
        self.special_tokens = {
            "<|endoftext|>": vocab.get("<|endoftext|>", 11),
            "<|pad|>": vocab.get("<|pad|>", 2023),
        }
        self.eos_id: int = self.special_tokens["<|endoftext|>"]
        self.pad_id: int = self.special_tokens["<|pad|>"]
        self.bos_id = None  # Falcon hat keine BOS-Konvention
        print(f"[tokenizer_hf] #words: {self.n_words} - EOS: {self.eos_id} - PAD: {self.pad_id}")

    def encode(
        self,
        s: str,
        *,
        bos: bool = False,
        eos: bool = False,
        allowed_special: Union[Literal["all"], AbstractSet[str]] = set(),
        disallowed_special: Union[Literal["all"], Collection[str]] = (),
    ) -> List[int]:
        ids = self.model.encode(s, add_special_tokens=False).ids
        if bos and self.bos_id is not None:
            ids = [self.bos_id] + ids
        if eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, t: Sequence[int]) -> str:
        # skip_special_tokens=False: Special Tokens bleiben als Text sichtbar
        # (eval-Skripte splitten z.B. auf "<|endoftext|>").
        return self.model.decode(list(t), skip_special_tokens=False)
