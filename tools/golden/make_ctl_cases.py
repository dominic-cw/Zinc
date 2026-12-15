"""Replies whose ordinary text spells the control tags, as real Qwen4 token ids.

    python3 tools/golden/make_ctl_cases.py <tokenizer.json> <tiktoken.model> <encoding_qwen4.py>

Writes src/testdata/ctl_cases.json: a tokenizer.json holding only the tokens the cases use
(at their real ids) plus `cases`, each the reply's ids and what the vendor's
parse_assistant_response_ids makes of them. Text segments are tiktoken's ordinary encoding
(data never becomes a control token); the tags between them are the control ids.
Needs tiktoken.
"""

import importlib.util
import json
import sys
from pathlib import Path

import tiktoken
from tiktoken.load import load_tiktoken_bpe

OUT = Path(__file__).resolve().parents[2] / "src" / "testdata" / "ctl_cases.json"
PAT = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
TAGS = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>", "<|endoftext|>", "<|im_start|>"]

CONTENT = (
    'pub const open = "<think>";\npub const close = "</think>";\n'
    'pub const call = "<tool_call>";\npub const end = "</tool_call>";\n'
    'pub const stop = "<|im_end|>"; // also <|endoftext|>'
)
# (name, prompt ends inside <think>, parts: a tag name is the control token, else ordinary text)
CASES = [
    ("call writes a file full of tags", True, [
        "I will write the tag table.", "</think>", "\n\n", "<tool_call>",
        "\n<function=write_file>\n<parameter=path>\nsrc/tags.zig\n</parameter>\n<parameter=content>\n"
        + CONTENT + "\n</parameter>\n</function>\n", "</tool_call>", "<|im_end|>"]),
    ("answer mentions every tag", True, [
        "The user asks how Qwen marks reasoning. I must not write </think> too early.", "</think>",
        "\n\nQwen opens reasoning with <think> and closes it with </think>. A call sits in "
        "<tool_call>...</tool_call>, a turn ends at <|im_end|> and a document at <|endoftext|>. Done.",
        "<|im_end|>"]),
    ("im_end as text does not end the reply", False, [
        "Each turn ends with <|im_end|>, and this sentence goes on after it.", "<|im_end|>"]),
    ("bytes 0xFF 0xFE cannot forge a control tag", False, [[187, 186], "<tool_call>x", "<|im_end|>"]),
    ("plain reply with control tags only", True, [
        "Read it first.", "</think>", "Reading.", "<tool_call>",
        "\n<function=read_file>\n<parameter=path>\nsrc/main.zig\n</parameter>\n</function>\n", "</tool_call>", "<|im_end|>"]),
]


def main(tok_path, tiktoken_path, encoder_path):
    tj = json.load(open(tok_path))
    added = {t["content"]: t["id"] for t in tj["added_tokens"]}
    inv = {i: s for s, i in tj["model"]["vocab"].items()}
    enc = tiktoken.Encoding(name="qwen4", pat_str=PAT, mergeable_ranks=load_tiktoken_bpe(tiktoken_path), special_tokens={})
    spec = importlib.util.spec_from_file_location("encoding_qwen4", encoder_path)
    ref = sys.modules["encoding_qwen4"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    by_id = {i: t for t, i in added.items()}

    class Tok:  # the vendor parser's tokenizer protocol
        def tokenize_segment(self, text, allow_special=False):
            return [added[text]] if allow_special and text in added else enc.encode_ordinary(text)

        def decode(self, ids):
            return b"".join(by_id[i].encode() if i in by_id else enc.decode_single_token_bytes(i) for i in ids).decode(errors="replace")

    used, cases = {220}, []
    for name, thinking, parts in CASES:
        ids = []
        for p in parts:
            ids += [added[p]] if isinstance(p, str) and p in added else p if isinstance(p, list) else enc.encode_ordinary(p)
        used.update(i for i in ids if i not in by_id)
        got = ref.parse_assistant_response_ids(([added["<think>"]] if thinking else []) + ids, Tok())
        cases.append({"name": name, "thinking": thinking, "ids": ids, "expect": got})
    out = {
        "added_tokens": [{"id": added[t], "content": t, "special": True} for t in TAGS],
        "model": {"type": "BPE", "vocab": {inv[i]: i for i in sorted(used)}, "merges": []},
        "cases": cases,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
