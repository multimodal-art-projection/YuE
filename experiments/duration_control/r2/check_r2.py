"""Focused launch gates, using the actual snapshot and the actual native outputs."""
import sys
from collections import Counter

from r2_common import BUCKETS, CHECKS, PROMPTS, SEED, read, save, utc
import duration_planner as dp
from r2_protocol import LEFT, annotate_abc_for_training, strip_r2_annotations, tokenizer
from r2_guard import OUTRO, SILENCE, R2ClockGuard, clock

HEADER = ('X:1\nT:\nM:4/4\nL:1/32\nQ:1/4=120\n'
          'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n'
          'V: Ins clef=treble name="Ins Melody" snm="Inst."\nK:C\n')


def block(meter="", bars="Z2"):
    return f"V: Vocal\n{meter}{bars}|\nV: Ins\n{meter}{bars}|\n"


def text_tests():
    tok = tokenizer()
    panel = read(PROMPTS)
    assert len(panel) == len({p["id"] for p in panel}) == 36
    assert all(p["seed"] == SEED for p in panel)
    for b in BUCKETS:
        for group in ("qq_heldout", "rich_ood"):
            rows = [p for p in panel if p["target_s"] == b and p["group"] == group and not p["is_pair"]]
            assert len(rows) == 2 and sum(p["render_audio"] for p in rows) == 1
    pairs = Counter(p["pair_id"] for p in panel if p["is_pair"])
    assert len(pairs) == 6 and set(pairs.values()) == {2}
    for pid in pairs:
        a, b = (p for p in panel if p["pair_id"] == pid)
        assert a["target_s"] < b["target_s"] and (a["lyrics"], a["style"]) == (b["lyrics"], b["style"])
        assert not (a["render_audio"] or b["render_audio"])
    for head, extra in [("K:C\n", clock(192)), ("|\n", clock(24)), ("|\n", clock(16)+"% outro\n")]:
        assert tok.encode(head + extra) == tok.encode(head) + tok.encode(extra)
    assert tok.encode("%") == [4]
    assert [tok.decode([i]) for i in SILENCE+OUTRO] == [
        " silence", " Silence", " silenced", " outro", " Out", " outros"]

    # All-rest parser fixture, including a fractional measure and every decision type.
    raw = HEADER + "% pre-chorus\n" + block() + block("M:9/8\n", "Z") + "% outro\n" + block("M:4/4\n")
    args = dict(requested_tags="English, 84 BPM, 3/4", lyrics="Daylight", tok=tok)
    ids, first, weights = annotate_abc_for_training(raw, 96, **args)
    assert ids[0] == dp.EOD and ids[first-1] == dp.ABC_START and ids[-1] == dp.ABC_END
    assert not any(weights[:first]) and weights[-1] == 3.5
    assert tok.decode(ids[1:first-1]) == (dp.INSTRUCTIONS["full"] +
        "\n[Duration]\n96s\n[Tags]\nEnglish, 84 BPM, 3/4\n[Lyrics]\nDaylight\n")
    annotated = tok.decode(ids[first:-1])
    assert strip_r2_annotations(annotated) == raw
    assert LEFT.findall(annotated) == [clock(i) for i in (192, 184, 180, 172)]
    expected = [1.] * (len(ids)-first)
    for m in LEFT.finditer(annotated):
        start = len(tok.encode(annotated[:m.start()]))
        end = start + len(tok.encode(m[0]))
        expected[start:end] = [0.] * (end-start)
        expected[end] = 3.5
    for name in (" pre-chorus", " outro"):
        start = len(tok.encode(annotated.split("%"+name)[0] + "%"))
        for j in range(len(tok.encode(name))):
            expected[start+j] = 3.5
    assert weights[first:] == expected
    vanilla, i, w = annotate_abc_for_training(raw, 96, vanilla=True, **args)
    assert not any(w[:i]) and set(w[i:]) == {1.}
    assert "[Duration]" not in tok.decode(vanilla[1:i-1]) and tok.decode(vanilla[i:-1]) == raw

    g = R2ClockGuard(96, "clock_only")
    streamed = []
    for t in tok.encode(raw):
        streamed.append(t)
        streamed.extend(tok.encode(g.feed(tok.decode([t]))))
        assert not g.mask_end(0, 4096) and not g.force_end() and not g.bans()
    assert streamed == ids[first:-1] and g.elapsed_q == 20.5 and g.meter_switches == 2

    g = R2ClockGuard(64, "base_guard_v2")
    assert not g.feed(HEADER)
    g.feed("%")
    assert g.bans() == SILENCE + OUTRO and g.mask_end(0, 4096)
    g.feed(" verse\n")
    for _ in range(6):
        assert not g.feed(block(bars="Z4"))
    assert g.R == g.W_close == 32 and g.ready and not g.seen_outro
    g.feed("%")
    assert g.bans() == SILENCE
    g.feed(" outro\n")
    assert g.outro_source == "natural" and not g.ready
    assert not g.feed(block(bars="Z4")) and not g.force_end()
    g.feed(block())
    assert g.R == 8 and not g.mask_end(0, 4096)
    g.feed(block())
    assert g.force_end()
    g = R2ClockGuard(64, "r2_guard_v2")
    assert g.feed(HEADER) == clock(128)
    for _ in range(6):
        g.feed(block(bars="Z4"))
    assert g.feed(block(bars="Z4")) == clock(16) + "% outro\n"
    assert g.outro_source == "injected" and not g.ready
    assert not g.mask_end(3968, 4096)
    g = R2ClockGuard(50, "base_guard_v2")
    g.feed(HEADER+"% verse")
    g.feed("\n%")
    assert g.bans() == SILENCE + OUTRO
    g = R2ClockGuard(8, "r2_guard_v2")
    g.feed(HEADER)
    g.feed("V: Vocal\nZ4-|\nV: Ins\nZ4|\n")
    assert not g.force_end() and g.mask_end(0, 4096)
    return dict(bpe=3, round_trip=True, weights=True, streamed=True, meter_switches=2,
                guard=True, prompts=len(panel), matched_pairs=len(pairs), utc=utc())


if __name__ == "__main__":
    if sys.argv[1] == "text":
        result = text_tests()
        save(CHECKS / "text.json", result)
    elif sys.argv[1] == "parity":
        from r2_train_lora import parity
        result = parity()
        save(CHECKS / "parity.json", result)
    else:
        raise ValueError(sys.argv)
    print(result)
