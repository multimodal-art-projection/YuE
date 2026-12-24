"""Targeted pre-launch checks. Run inside the assigned YuE2 checkout."""

import argparse
import json
from itertools import islice

import duration_planner as dp
from yue2.tokenization_yue2 import YuE2TextTokenizer


def check_text(tok, prompts):
    from collections import Counter
    assert len(prompts) == len({p["id"] for p in prompts}) == 24
    assert Counter(p["stress_type"] for p in prompts if p["is_stress"]) == {
        "short_lyrics_long_target": 2, "long_lyrics_short_target": 2}
    for t in (45, 75, 105, 150, 210, 270):
        for group in ("qq_heldout", "rich_ood"):
            pair = [p for p in prompts if p["bucket_s"] == t and p["group"] == group]
            assert len(pair) == 2 and sum(p["render_audio"] for p in pair) == 1
            assert all(p["target_s"] == t and p["seed"] == 831001 for p in pair)
    n = 0
    for section in ("intro", "verse2", "pre-chorus", "bridge_A", "outro"):
        for cur, total in ((0, 4), (7, 12), (54, 105), (123, 321)):
            head, tail = f"\n% {section}", f"{cur}/{total}]\n"
            assert tok.encode(head + " [" + tail) == tok.encode(head) + [508] + tok.encode(tail)
            n += 1
    for total in (4, 11, 100, 237):
        tail = ", intro=4, verse=8]\n"
        assert (tok.encode(dp.BUDGET + str(total) + tail) ==
                tok.encode(dp.BUDGET) + tok.encode(str(total)) + tok.encode(tail))
    samples = []
    with (dp.ROOT / "data_prep/dataset_qq_v1/train.jsonl").open() as rows:
        for line in islice(rows, 6):
            row = json.loads(line)
            raw = row["abc"]
            clean = dp.strip_duration_annotations(raw)
            assert raw != clean and dp.BUDGET not in clean and not dp.COUNTER.search(clean)
            samples.append(row["id"])
    for meter, unit, want in [("6/8", "16", 20), ("2/4", "32", 30), ("4/4", "16", 15)]:
        g = dp.BarGuard(30)
        g.feed(f'X:1\nT:\nM:{meter}\nL:1/{unit}\nQ:1/4=120\nV: Vocal clef=treble\nV: Ins clef=treble\nK:C\n')
        assert g.target == want and g.mask_end(0, 4096) and not g.mask_end(3968, 4096)
        for _ in range((want + 3) // 4):
            g.feed("V: Vocal\nZ4|\n")
            assert not g.force_end()
            g.feed("V: Ins\nZ|Z3|\n")
        assert g.force_end() and g.vocal == g.ins == g.completed
    return dict(section_bpe_cases=n, budget_bpe_cases=4, qq_roundtrip=samples,
                meter_and_guard_cases=3, prompts=len(prompts))


def check_cuda(tok, prompts):
    import torch
    p = prompts[0]
    assert p["group"] == "qq_heldout"
    pipe = dp.clean_pipeline()
    request = dp.vanilla(p)
    plan = pipe.plan(request=request)
    pipe.close()
    model = dp.base_model()
    pre = dp.prefix(p, tok, "T0")
    ids, timing, truncated = dp.native_rows(model, [pre], dp.ABC, [p["seed"]], "abc")[0]
    assert ids and ids == plan.abc_ids and truncated == plan.truncated, "T0 vs plan mismatch"
    print("T0 exact", len(ids), timing["execution"], flush=True)
    x = torch.tensor([pre], device="cuda")
    with torch.inference_mode():
        ref = model(x, use_cache=False).logits
    adapter = dp.attach(model, "best-epoch3")
    with torch.inference_mode(), adapter.disable_adapter():
        alt = adapter(x, use_cache=False).logits
        diff = (ref - alt).abs().max().item()
    assert diff == 0.0, diff
    print("Adapter disabled max difference", diff, flush=True)
    model = dp.merge(adapter)
    prefix = dp.prefix(p, tok, "T2")
    ids, info, truncated = dp.controlled_rows(model, tok, [p], [prefix])[0]
    text = tok.decode(ids)
    result = dp.describe(text)
    print(json.dumps(dict(id=p["id"], valid=result["abc_valid"], error=result.get("error"),
                          **info)), flush=True)
    assert not truncated and info["counter_injections"] and info["budget_injections"]
    assert info["end_reason"] == "aligned_abc_end" and info["clean_end"]
    assert info["bars_vocal"] == info["bars_ins"] == result["bars"] >= info["target_bars"]
    assert result["abc_valid"] and result["stripped_abc"].endswith("|\n")
    assert text.startswith("X:1\n") and prefix[-1] == dp.ABC_START
    assert result["unit"] == info["header"][3][2:]
    assert all(f" [{cur}/{total}]\n" in text for cur, total in info["counter_injections"])
    assert f'{dp.BUDGET}{info["target_bars"]},' in text
    t3 = dp.polish(result, p["target_s"])
    assert (
        t3["abc_valid"] and abs(t3["T_abc"] * t3["bpm"] - result["T_abc"] * result["bpm"]) < 1e-8)
    return dict(seed=p["seed"], t0_plan_ids_equal=True, t0_tokens=len(plan.abc_ids),
                t0_execution=timing["execution"], disabled_max_abs_diff=diff,
                t2=dict(id=p["id"], valid=True, unit=result["unit"], T_abc=result["T_abc"], **info),
                t3_bpm=t3["bpm"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=["text", "cuda"], required=True)
    args = parser.parse_args()
    tok = YuE2TextTokenizer(dp.MODEL / "qwen.tiktoken")
    prompts = json.loads(dp.PROMPTS.read_text())
    print(json.dumps((check_text if args.part == "text" else check_cuda)(tok, prompts)))
