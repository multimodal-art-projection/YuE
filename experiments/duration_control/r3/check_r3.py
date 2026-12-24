"""Focused, snapshot-native protocol, weighting and GPU acceptance checks."""
import re
import sys

from r3_common import CHECKS, PROMPTS, R2, read, rows, save, utc
from r3_protocol import annotate_r3_for_training, prompt_ids, strip_r3_annotations, tokenizer
from r3_guard import OUTRO, SILENCE, R3ClockGuard, budget, inline, closing, outro
from check_r2 import HEADER, block
import duration_planner as dp


def audit(tok, raw, p):
    prefix = prompt_ids(p, tok)
    ids, first, weights = annotate_r3_for_training(prefix, raw, p["target_s"])
    assert ids[0] == dp.EOD and ids[first-1] == dp.ABC_START and ids[-1] == dp.ABC_END
    assert tok.decode(ids[1:first-1]) == (dp.INSTRUCTIONS["full"] +
        f'\n[Duration]\n{p["target_s"]}s\n[Tags]\n{p["style"]}\n[Lyrics]\n{p["lyrics"]}\n')
    text = tok.decode(ids[first:-1])
    assert strip_r3_annotations(text) == raw
    # Derive expected positions independently from the rendered lines.
    expected = [0.] * first + [1.] * (len(ids)-first)
    pos = first
    sections = closings = 0
    was_close = False
    for line in text.splitlines(keepends=True):
        n = len(tok.encode(line))
        if re.fullmatch(r"% \[(?:budget: |left=)\d+q\]\n", line):
            expected[pos:pos+n] = [0.] * n
            was_close = line.startswith("% [left=")
            if was_close:
                expected[pos+n] = 8.
                closings += 1
        else:
            match = re.fullmatch(r"%( \[left=\d+q\])( [\w-]+)\n", line)
            if match:
                assert not was_close
                k = len(tok.encode(match[1]))
                m = len(tok.encode(match[2]))
                expected[pos+1:pos+1+k] = [0.] * k
                expected[pos+1+k:pos+1+k+m] = [8.] * m
                sections += m
            was_close = False
        pos += n
    assert pos == len(ids)-1 and weights == expected
    vanilla, j, w = annotate_r3_for_training(prompt_ids(p, tok, False), raw, p["target_s"], vanilla=True)
    assert not any(w[:j]) and set(w[j:]) == {1.}
    assert "[Duration]" not in tok.decode(vanilla[1:j-1]) and tok.decode(vanilla[j:-1]) == raw
    guard = R3ClockGuard(p["target_s"])
    stream = []
    for t in tok.encode(raw):
        suffix = guard.feed(tok.decode([t]))
        assert not guard.error and not guard.mask_end(0, 4096) and not guard.force_end() and not guard.bans()
        if guard.event == "closing":
            assert guard.ready and not guard.open_tie and 0 <= guard.R <= 16
        if guard.event == "section":
            assert t == 4 and not guard.open_tie
        if suffix and guard.R > 16:
            assert guard.event in ("section", "budget")
        stream.append(t)
        stream.extend(tok.encode(suffix))
    assert stream == ids[first:-1] and float(guard.elapsed_q) == float(dp.parse_abc(raw).voices["Ins"].time)
    return dict(id=p["id"], meter=raw.splitlines()[2], meter_switches=guard.meter_switches,
                tie_count=raw.count("-|"), skipped_tied_sections=guard.skipped_ties,
                tokens=len(stream), section_tokens=sections, closing_tokens=closings,
                weighted_end=weights[-1] == 8., abc_valid=True, streamed=True, round_trip=True,
                mid_section_above_16=0, mid_tie=0)


def text_tests():
    tok = tokenizer()
    panel = read(PROMPTS)
    assert len(panel) == len({p["id"] for p in panel}) == 36
    assert tok.encode("%") == [4]
    assert [tok.decode([i]) for i in SILENCE+OUTRO] == [
        " silence", " Silence", " silenced", " outro", " Out", " outros"]
    sites = {"budget_after_K": ("K:C\n", budget(192)), "closing": ("|\n", closing(0)),
             "closing_outro": ("|\n", outro(12))}
    for s in ("intro", "verse", "prechorus", "pre-chorus", "chorus", "bridge", "outro", "interlude"):
        sites["sec_"+s] = ("%", inline(96), " "+s+"\n")
    checks = {k: {"eq": tok.encode("".join(v)) == sum((tok.encode(x) for x in v), [])}
              for k, v in sites.items()}
    assert all(x["eq"] for x in checks.values()), checks
    story = next(p for p in panel if p["id"] == "story-2-Mandarin-105")
    reference = next(r for r in read(R2/"T0.json") if r["id"] == story["id"])
    assert reference["abc_valid"] and reference["stripped_abc"].splitlines()[2] == "M:3/8"
    regression = audit(tok, reference["stripped_abc"], story)
    multi = next(r for r in rows(R2/"data/pool1.jsonl") if r["meter_switches"] == 2
                 and r["stripped_abc"].count("-|\n") >= 5)
    tied = next(r for r in rows(R2/"data/pool1.jsonl") if re.search(
        r"-\|\n(?:V: Ins\n[^\n]*\n)?% ", r["stripped_abc"]))
    examples = [audit(tok, r["stripped_abc"], r) for r in (multi, tied)]
    assert examples[1]["skipped_tied_sections"]
    raw = HEADER + "% pre-chorus\n" + block(bars="Z4") + block() + "% outro\n" + block()
    fixture = audit(tok, raw, {**story, "id": "closing-fixture", "target_s": 16})
    assert fixture["weighted_end"] and fixture["closing_tokens"] == 3 and fixture["section_tokens"] == 4
    g = R3ClockGuard(64, "r3_guard_v2")
    assert g.feed(HEADER) == budget(128) and g.feed("%") == inline(128)
    assert g.bans() == SILENCE + OUTRO and g.mask_end(0, 4096)
    g.feed(" verse\n")
    for _ in range(6):
        assert not g.feed(block(bars="Z4"))
    assert g.R == g.W_close == 32
    assert g.feed("%") == inline(32) and g.bans() == SILENCE
    g.feed(" chorus\n")
    assert g.feed(block(bars="Z4")) == outro(16) and not g.ready
    assert g.feed(block()) == closing(8) and not g.mask_end(0, 4096)
    assert g.feed(block()) == closing(0) and g.force_end()
    g = R3ClockGuard(8, "r3_guard_v2")
    g.feed(HEADER)
    assert g.feed(block(bars="Z4")) == closing(0) and g.force_end() and not g.seen_outro
    return dict(bpe=checks, eq=True, round_trip=True, weights=True, streamed=True, guard=True,
                vanilla=True, story=regression, representative=examples, fixture=fixture, utc=utc())


if __name__ == "__main__":
    gate = sys.argv[1]
    if gate == "text":
        result = text_tests()
    elif gate == "parity":
        from r3_train_lora import parity
        result = parity()
    else:
        raise ValueError(gate)
    save(CHECKS / (gate+".json"), result)
    print(result)
