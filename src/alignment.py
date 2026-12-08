from __future__ import annotations

from difflib import SequenceMatcher

IGNORE = -100


def segmented_to_raw(raw: str, segmented: str) -> tuple[list[int | None], str | None]:
    mapping: list[int | None] = [None] * len(segmented)
    for tag, a, b, c, d in SequenceMatcher(None, raw, segmented, autojunk=False).get_opcodes():
        if tag == "equal":
            mapping[c:d] = list(range(a, b))
        elif any(not ch.isspace() for ch in raw[a:b]) or any(
            not ch.isspace() and ch != "_" for ch in segmented[c:d]
        ):
            return mapping, "segmentation_changed_nonspace_characters"
    return mapping, None


def encode_aligned(row: dict, tokenizer, max_length: int) -> tuple[dict, dict]:
    text = row["model_text"]
    tokens = tokenizer.tokenize(text)
    plain_ids = tokenizer.convert_tokens_to_ids(tokens)
    if plain_ids != tokenizer.encode(text, add_special_tokens=False):
        raise ValueError("Token-to-ID parity failed")
    offsets, cursor, offset_issue = [], 0, None
    for token in tokens:
        piece = token[:-2] if token.endswith("@@") else token
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if not text.startswith(piece, cursor):
            offset_issue = "subword_reconstruction_mismatch"
            break
        offsets.append((cursor, cursor + len(piece)))
        cursor += len(piece)
    if offset_issue is None and text[cursor:].strip():
        offset_issue = "unconsumed_segmented_characters"
    special_count = tokenizer.num_special_tokens_to_add(pair=False)
    ids = plain_ids[:max_length - special_count]
    input_ids = tokenizer.build_inputs_with_special_tokens(ids)
    special = tokenizer.get_special_tokens_mask(ids, already_has_special_tokens=False)
    raw_map, mapping_issue = segmented_to_raw(row["text"], text)
    labels = [IGNORE] * len(input_ids)
    spans = row.get("span_indices")
    issue = offset_issue or mapping_issue
    retained_positive = 0
    if spans is not None and issue is None:
        span_set = set(spans)
        subword = 0
        for position, is_special in enumerate(special):
            if is_special:
                continue
            start, end = offsets[subword]
            chars = {i for i in raw_map[start:end] if i is not None and not row["text"][i].isspace()}
            if chars:
                labels[position] = int(bool(chars & span_set))
                retained_positive += labels[position]
            subword += 1
        if span_set and not retained_positive:
            labels = [IGNORE] * len(input_ids)
            issue = "positive_span_not_retained_after_truncation"
    if any(i < 0 or i >= len(row["text"]) for i in spans or []):
        raise ValueError("Raw character span outside text")
    padding = max_length - len(input_ids)
    payload = {
        "input_ids": input_ids + [tokenizer.pad_token_id] * padding,
        "attention_mask": [1] * len(input_ids) + [0] * padding,
        "main_labels": row["main_label"],
        "target_labels": row["target_labels"],
        "span_labels": labels + [IGNORE] * padding,
    }
    audit = {"row_id": row["row_id"], "span_available": spans is not None,
             "issue": issue, "positive_tokens_retained": retained_positive,
             "truncated": len(plain_ids) > len(ids), "token_id_parity": True}
    return payload, audit
