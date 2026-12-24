"""One BPE contract for native hindsight training and incremental AR decoding."""
import re
from functools import lru_cache

import r2_common
import duration_planner as dp
from r2_guard import OUTRO_LINE, SILENCE_LINE, R2ClockGuard

LEFT = re.compile(r"^% \[left: \d+q\][ \t]*(?:\r?\n|$)", re.M)
SECTION = re.compile(r"^%( +[A-Za-z][A-Za-z0-9_-]*)")
TERMINAL = re.compile(r"^% \[left: \d+q\][ \t]*(?:\r?\n)?\Z", re.M)


@lru_cache(None)
def tokenizer():
    from yue2.tokenization_yue2 import YuE2TextTokenizer
    return YuE2TextTokenizer(dp.MODEL / "qwen.tiktoken")


def _strip_and_parse(abc_text):
    clean = LEFT.sub("", abc_text)
    after = dp.parse_abc(clean)
    if clean != abc_text:
        # parse_abc rejects any comment after the final measure. Only remove
        # that terminal attention-only clock from its view of the annotated text.
        before = dp.parse_abc(TERMINAL.sub("", abc_text))
        if (before.voices, before.unit, before.bpm) != (after.voices, after.unit, after.bpm):
            raise dp.AbcError("clock removal changed native music")
    return clean, after


def strip_r2_annotations(abc_text):
    return _strip_and_parse(abc_text)[0]


def describe(text, truncated=False, **info):
    row = dict(raw_abc=text, stripped_abc=LEFT.sub("", text), truncated=truncated,
               abc_valid=False, **info)
    raw = row["stripped_abc"]
    row.update(silence=len(SILENCE_LINE.findall(raw)), seen_outro=bool(OUTRO_LINE.search(raw)))
    if row["seen_outro"] and not row.get("outro_source"):
        row["outro_source"] = "natural"
    if truncated:
        row["error"] = "token limit"
        return row
    try:
        clean, score = _strip_and_parse(text)
    except (ValueError, OverflowError) as exc:
        row["error"] = str(exc)
        return row
    vocal, ins = score.voices["Vocal"], score.voices["Ins"]
    vr, ir = dp.rest_bars(vocal), dp.rest_bars(ins)
    n = len(vocal.bars)
    end = n
    while end and end-1 in vr and end-1 in ir:
        end -= 1
    meters = [dp.meter_value(clean.splitlines()[2][2:])] + [bar[2] for bar in vocal.bars]
    row.update(abc_valid=True, T_abc=float(vocal.time * 60 / score.bpm), bpm=score.bpm, bars=n,
               elapsed_q=float(vocal.time), rest_ratio=len(vr & ir)/n, both_rest=len(vr & ir)/n,
               vocal_rest_ratio=len(vr)/n, terminal_empty_bars=n-end,
               meter_switches=sum(a != b for a, b in zip(meters, meters[1:])))
    return row


def prompt_ids(p, tok, duration=True):
    if not duration:
        request = dp.SongRequest(style=p["style"], lyrics=p["lyrics"], seed=p["seed"], id=p["id"])
        return dp.token_prefixes(request, tok)
    prompt = (f"{dp.INSTRUCTIONS['full']}\n[Duration]\n{p['target_s']}s\n"
              f"[Tags]\n{p['style']}\n[Lyrics]\n{p['lyrics']}\n")
    return [dp.EOD] + tok.encode(prompt) + [dp.ABC_START]


def annotate_abc_for_training(abc_text, target_s, *, requested_tags="", lyrics="", tok=None,
                              vanilla=False):
    tok = tok or tokenizer()
    p = dict(style=requested_tags, target_s=target_s, lyrics=lyrics, seed=r2_common.SEED, id="train")
    ids = prompt_ids(p, tok, not vanilla)
    first = len(ids)
    weights = [0.] * first
    if LEFT.search(abc_text):
        raise ValueError("hindsight input contains non-native clock annotations")
    if vanilla:
        music = tok.encode(abc_text) + [dp.ABC_END]
        return ids + music, first, weights + [1.] * len(music)
    tracker = R2ClockGuard(target_s, "clock_only")
    decision = False
    chunks = []
    for line in abc_text.splitlines(keepends=True):
        part = tok.encode(line)
        w = [1.] * len(part)
        if decision:
            w[0] = 3.5
        match = SECTION.match(line)
        if match:
            start = len(tok.encode("%"))
            end = len(tok.encode(match[0]))
            if part[:end] != tok.encode(match[0]):
                raise ValueError("section name straddles BPE boundary")
            w[start:end] = [3.5] * (end-start)
        chunks.append(line)
        ids.extend(part)
        weights.extend(w)
        suffix = tracker.feed(line)
        if tracker.error:
            raise ValueError(tracker.error)
        decision = bool(suffix)
        if suffix:
            chunks.append(suffix)
            extra = tok.encode(suffix)
            ids.extend(extra)
            weights.extend([0.] * len(extra))
    annotated = "".join(chunks)
    if LEFT.sub("", annotated) != abc_text or tok.encode(annotated) != ids[first:]:
        raise ValueError("non-reversible annotation or inconsistent BPE boundaries")
    ids.append(dp.ABC_END)
    weights.append(3.5 if decision else 1.)
    assert len(weights) == len(ids)
    return ids, first, weights
