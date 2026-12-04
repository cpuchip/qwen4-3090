#!/usr/bin/env python3
"""H66: run b12973's convert_hf_to_gguf.py for a DFlash/DFlash2 draft whose target is Qwen4 (qwen4exp family).

Upstream bug at b12973: DFlashModel.set_vocab calls target_cls.set_vocab(self), and Qwen4ExpTextModel.set_vocab uses
super(), which raises "obj must be an instance or subtype of type" on a DFlashModel. This driver replays what
Qwen4ExpTextModel.set_vocab does for a real target, on the draft object, with explicit class calls:
  - point dir_model at tokenizer-compat/ when the target has no root tokenizer.json (Qwen4ExpTextModel.set_vocab);
  - call TextModel.set_vocab (the only set_vocab after Qwen4ExpTextModel in its MRO);
  - map the pre-tokenizer "qwen35" to "qwen4" when tokenizer.json has model.ignore_merges
    (Qwen4ExpTextModel.get_vocab_base_pre);
  - then the mask token id, as DFlashModel.set_vocab does after the vocab.
Other targets take the unpatched path. Upstream files are not edited."""
import json, sys
sys.path.insert(0, "/opt/llama")
import conversion.qwen as q
from conversion.base import TextModel, logger

_orig = q.DFlashModel.set_vocab

def _set_vocab(self):
    tgt = self.target_model_dir
    arch = (json.load(open(tgt / "config.json")).get("architectures") or [""])[0]
    if not arch.startswith(("Qwen4Exp", "Qwen4Moe", "Qwen4For")):
        return _orig(self)
    logger.info(f"H66 driver: Qwen4 target {arch}; vocab via TextModel.set_vocab on {tgt}")
    original = self.dir_model
    compat = tgt / "tokenizer-compat"
    self.dir_model = compat if (not (tgt / "tokenizer.json").is_file() and (compat / "tokenizer.json").is_file()) else tgt
    base_pre = TextModel.get_vocab_base_pre
    def _pre(tokenizer, _self=self):
        res = base_pre(_self, tokenizer)
        tj = _self.dir_model / "tokenizer.json"
        if res == "qwen35" and tj.is_file():
            with open(tj, encoding="utf-8") as f:
                if json.load(f).get("model", {}).get("ignore_merges"):
                    res = "qwen4"
        logger.info(f"H66 driver: tokenizer pre = {res}")
        return res
    self.get_vocab_base_pre = _pre
    try:
        TextModel.set_vocab(self)
    finally:
        self.dir_model = original
        del self.get_vocab_base_pre
    mask_token_id = self.hparams.get("dflash_config", {}).get("mask_token_id")
    if mask_token_id is not None:
        self.gguf_writer.add_mask_token_id(mask_token_id)

q.DFlashModel.set_vocab = _set_vocab
import convert_hf_to_gguf
sys.argv = ["convert_hf_to_gguf.py"] + sys.argv[1:]
convert_hf_to_gguf.main()
