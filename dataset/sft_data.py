"""Select and encode RainPocket SFT samples from source JSONL."""

import argparse
from contextlib import closing
from decimal import Decimal, InvalidOperation
import json
import random

import numpy as np

from dataset.jsonl_rows import sequential_rows, shuffled_rows


MIX = {"no_think": 60, "think": 25, "agent": 15}
AGENT_SOURCES = ("Tool_Use", "Search_Agent", "General_Agent")
MAX_AGENT_CALLS = 4


def token_budget(value):
    units = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}
    suffix = value[-1:].lower()
    try:
        amount = Decimal(value[:-1] if suffix in units else value) * units.get(suffix, 1)
        if amount.is_finite() and amount >= 1 and amount == amount.to_integral_value():
            return int(amount)
    except InvalidOperation:
        pass
    raise argparse.ArgumentTypeError("expected a positive token count, such as 200M")


def assistant_mask_template(template):
    """Mark assistant output (including EOS) without changing rendered text."""
    assistant_start = '{%- elif message.role == "assistant" %}'
    tool_start = '{%- elif message.role == "tool" %}'
    prefix, _, rest = template.partition(assistant_start)
    assistant, _, suffix = rest.partition(tool_start)
    header = r"'<|im_start|>' + message.role + '\n<think>\n'"
    body_start = "{%- if true %}"
    body_end = "{%- endif %}\n        {%- if message.tool_calls %}"
    eos = r"{{- '<|im_end|>\n' }}"
    if not suffix or any(assistant.count(part) != 1 for part in (header, body_start, body_end, eos)):
        raise ValueError("Expected the MiniRain chat template for assistant-only masking")
    assistant = assistant.replace(body_start, r"{{- '<|im_start|>assistant\n' }}" + "{%- set assistant_body %}")
    assistant = assistant.replace(header, r"'<think>\n'")
    assistant = assistant.replace(body_end, "{%- if message.tool_calls %}")
    assistant = assistant.replace(eos, (
        "{{- '<|im_end|>' }}{%- endset %}"
        "{%- if message.sft_target %}{% generation %}{{- assistant_body -}}{% endgeneration %}"
        "{%- else %}{{- assistant_body -}}{%- endif %}{{- '\\n' }}"
    ))
    return prefix + assistant_start + assistant + tool_start + suffix


def encode(row, tokenizer, template, group, seq_length, *, filter_agent=True):
    if not isinstance(row, dict) or not isinstance(row.get("messages"), list):
        return None, "invalid"
    messages = []
    tool_calls = 0
    for original in row["messages"]:
        if not isinstance(original, dict) or original.get("role") not in ("system", "user", "assistant", "tool"):
            return None, "invalid"
        message = dict(original)
        role = message["role"]
        content = message.get("content")
        if role == "tool" and isinstance(content, (dict, list)):
            content = json.dumps(content, ensure_ascii=False)
        if content is not None and not isinstance(content, str):
            return None, "invalid"
        message["content"] = content or ""
        calls = message.get("tool_calls") or []
        if not isinstance(calls, list) or any(not isinstance(call, dict) for call in calls):
            return None, "invalid"
        if not message.get("reasoning_content") and isinstance(message.get("reasoning"), str):
            message["reasoning_content"] = message["reasoning"]
        message["sft_target"] = (
            role == "assistant" and bool(message["content"].strip() or calls or message.get("reasoning_content"))
            and all(message.get(field) not in (False, 0) for field in ("loss", "loss_mask", "loss_weight", "trainable"))
        )
        messages.append(message)
        tool_calls += len(calls)
    if not messages or messages[-1]["role"] != "assistant" or not any(m["role"] == "user" for m in messages):
        return None, "invalid"

    tools = row.get("tools") or None
    if tools is not None and (not isinstance(tools, list) or any(not isinstance(tool, dict) for tool in tools)):
        return None, "invalid"
    if filter_agent and group == "agent" and (
        not tools or tool_calls > MAX_AGENT_CALLS or not messages[-1]["content"].strip()
        or (tool_calls and not any(m["role"] == "tool" for m in messages))
    ):
        return None, "agent_filter"
    encoded = tokenizer.apply_chat_template(messages, tools=tools, chat_template=template,
                                            return_dict=True, tokenize=True,
                                            return_assistant_tokens_mask=True, truncation=False)
    ids, mask = encoded["input_ids"], encoded["assistant_masks"]
    truncated = len(ids) > seq_length
    ids, mask = ids[:seq_length], mask[:seq_length]
    targets = sum(mask[1:])
    if not targets:
        return None, "no_targets_after_truncation" if truncated else "no_targets"
    return (ids, mask, targets, truncated), None


def pad_sft_row(item, seq_length, pad_token_id):
    ids, mask, _, _ = item
    input_row = np.full(seq_length, pad_token_id, dtype="<u2")
    mask_row = np.zeros(seq_length, dtype="u1")
    input_row[:len(ids)] = ids
    mask_row[:len(ids)] = mask
    mask_row[0] = 0
    return input_row, mask_row


def record_sft_row(stats, item):
    ids, _, target_count, truncated = item
    stats["rows"] += 1
    stats["input_tokens"] += len(ids)
    stats["supervised_tokens"] += target_count
    stats["truncated_rows"] += int(truncated)
    stats["rows_over_8k"] += int(len(ids) > 8192)
    stats["max_input_length"] = max(stats["max_input_length"], len(ids))


def discover_sft_sources(data_dir, *, capped=True):
    folders = {"no_think": data_dir / "2605/no_think", "think": data_dir / "2605/think"}
    sources_by_group = {group: sorted(folder.rglob("*.jsonl")) for group, folder in folders.items()}
    agent_dir = data_dir / "2609"
    if capped:
        sources_by_group["agent"] = sorted({
            path for source in AGENT_SOURCES
            for path in (*agent_dir.glob(f"{source}*.jsonl"), *(agent_dir / source).rglob("*.jsonl"))
        })
    else:
        sources_by_group["agent"] = sorted(agent_dir.rglob("*.jsonl"))
    missing = [group for group, paths in sources_by_group.items() if not paths]
    if (capped and missing) or len(missing) == len(sources_by_group):
        raise FileNotFoundError(f"Missing JSONL sources for {', '.join(missing)} under {data_dir}")
    sources = [path for paths in sources_by_group.values() for path in paths]
    source_groups = [group for group, paths in sources_by_group.items() for _ in paths]
    return sources, source_groups


def prepare_sft_sources(data_dir, tokenizer, template, tokens, seq_length, seed, *, self_only=False):
    if seq_length < 2 or not tokenizer.is_fast or tokenizer.pad_token_id is None:
        raise ValueError("Requires sequence length >= 2 and a fast tokenizer with PAD")
    sources, source_groups = ([], []) if self_only else discover_sft_sources(data_dir, capped=tokens is not None)
    identity_path = data_dir / "self/identity.jsonl"
    identity_lines = [line for line in identity_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    random.Random(seed).shuffle(identity_lines)
    identity = [encode(json.loads(line), tokenizer, template, "self", seq_length) for line in identity_lines]
    if not identity or any(reason or item[3] for item, reason in identity):
        raise ValueError("All self rows must contain a valid response and fit --seq-length. Run download_sft.py --state self.")
    identity = [item for item, _ in identity]
    self_tokens = sum(item[2] for item in identity)
    quotas = {}
    if self_only:
        if tokens is not None and tokens < self_tokens:
            raise ValueError(f"--tokens must fit all {self_tokens:,} self tokens")
    elif tokens is None:
        quotas = dict.fromkeys(MIX)
    else:
        quotas = {group: tokens * percent // 100 for group, percent in MIX.items()}
        quotas["no_think"] += tokens - sum(quotas.values()) - self_tokens
        if min(quotas.values()) <= 0:
            raise ValueError(f"--tokens is too small to fit {self_tokens:,} identity tokens plus the requested mix")
    quotas["self"] = self_tokens
    stats = {group: dict(rows=0, input_tokens=0, supervised_tokens=0, target_tokens=cap,
                         truncated_rows=0, rows_over_8k=0, max_input_length=0, skipped={})
             for group, cap in quotas.items()}

    return sources, source_groups, identity, stats


def select_sft_rows(sources, source_groups, tokenizer, template, seq_length, seed, stats, *, write):
    """Inspect source rows without storing token arrays, optionally applying quotas."""
    capped = stats["no_think"]["target_tokens"] is not None
    data_budget = sum(stats[group]["target_tokens"] for group in MIX) if capped else None
    pending = set(MIX)
    written = 0
    next_log = 1_000_000
    with closing(shuffled_rows(sources, seed) if capped else sequential_rows(sources)) as rows:
        for index, offset, raw in rows:
            group = source_groups[index]
            if group not in pending or not raw.strip():
                continue
            try:
                item, reason = encode(json.loads(raw), tokenizer, template, group, seq_length, filter_agent=capped)
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{sources[index]} at byte {offset}: {exc}") from exc
            if reason:
                skipped = stats[group]["skipped"]
                skipped[reason] = skipped.get(reason, 0) + 1
                continue
            remaining = stats[group]["target_tokens"] - stats[group]["supervised_tokens"] if capped else None
            if remaining is None or item[2] <= remaining:
                write(index, offset, item)
                record_sft_row(stats[group], item)
                written += item[2]
                if written >= next_log:
                    progress = f"{written:,}/{data_budget:,}" if capped else f"{written:,}"
                    print(f"[SFT data] {progress} supervised corpus tokens", flush=True)
                    next_log = (written // 1_000_000 + 1) * 1_000_000
            if item[2] == remaining:
                pending.remove(group)
                if not pending:
                    break
    exhausted = ({group: stats[group]["target_tokens"] - stats[group]["supervised_tokens"] for group in sorted(pending)}
                 if capped else {})
    for group, shortfall in exhausted.items():
        print(f"[Exhausted] {group}: {shortfall:,} supervised tokens short; "
              f"skipped={stats[group]['skipped']}", flush=True)
    if not capped:
        for group in MIX:
            summary = stats[group]
            print(f"[SFT data] {group}: {summary['rows']:,} rows, {summary['supervised_tokens']:,} supervised tokens, "
                  f"{summary['truncated_rows']:,} truncated; skipped={summary['skipped']}", flush=True)
    if not written:
        raise ValueError("No usable corpus rows found for the selected sequence length and data settings")
    return exhausted
