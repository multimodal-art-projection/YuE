"""Disjoint evaluation panel, epoch selection, paired responsiveness and symmetric T4."""
import gc
from collections import defaultdict
from statistics import fmean

from r2_common import BUCKETS, OUT, PROMPTS, Progress, read, save, utc
import duration_planner as dp
from r2_decode import symbolic_batch

BASE, T1, T3 = "Base-Guard-v2", "R2-LoRA-T1", "R2-LoRA-T3"
ARMS = ("T0", BASE, T1, T3)
RENDER = ("T0", BASE, T3)


def mean(xs):
    return fmean(xs) if xs else None


def fields(p):
    return {k: p[k] for k in ("id", "target_s", "language", "group", "seed", "is_pair",
                               "pair_id", "render_audio")}


def summary(rows, kind="symbolic"):
    n = len(rows)
    good = [r for r in rows if r["abc_valid"] and not r.get("truncated")
            and (kind == "symbolic" or r.get("rendered" if kind == "audio" else "screened"))]
    key = "T_abc" if kind == "symbolic" else "T_audio"
    errs = [abs(r[key]-r["target_s"]) for r in good]
    frac = [e/r["target_s"] for r, e in zip(good, errs)]
    out = dict(n=n, n_valid=len(good), abc_valid_rate=sum(r["abc_valid"] for r in rows)/n,
               within_5s_all=sum(e <= 5 for e in errs)/n, within_10pct_all=sum(f <= .1 for f in frac)/n,
               MAE_s=mean(errs), MAPE_pct=mean([100*f for f in frac]))
    if kind == "symbolic":
        out.update(natural_outro_rate=sum(r.get("outro_source") == "natural" for r in good)/n,
                   natural_stop_rate=sum(r["end_reason"] == "sampled_abc_end" for r in good)/n,
                   intervention_rate=sum(r["intervention"] for r in rows)/n,
                   mask_rate=sum(any(r.get("mask_counts", {}).values()) for r in rows)/n)
        for k in ("terminal_empty_bars", "meter_switches", "rest_ratio", "vocal_rest_ratio"):
            out[k] = mean([r[k] for r in good])
    else:
        out.update(mean_abs_drift_s=mean([abs(r["T_audio"]-r["T_abc"]) for r in good]),
                   failed=n-len(good))
        if kind == "t4":
            out["forced_music_end_rate"] = sum(r["end_reason"] == "forced_music_end" for r in good)/n
    return out


def response(rows):
    by_pair = defaultdict(list)
    for r in rows:
        if r["is_pair"]:
            by_pair[r["pair_id"]].append(r)
    details = {}
    for pid, pair in by_pair.items():
        a, b = sorted(pair, key=lambda r: r["target_s"])
        delta = b["target_s"]-a["target_s"]
        achieved = b["T_abc"]-a["T_abc"] if a["abc_valid"] and b["abc_valid"] else None
        details[pid] = dict(requested_delta=delta, achieved_delta=achieved,
                            slope=achieved/delta if achieved is not None else None)
    slopes = [x["slope"] for x in details.values() if x["slope"] is not None]
    assert len(details) == 6
    return dict(mean_slope=mean(slopes), n_valid=len(slopes), n=6, pairs=details)


def model_for(epoch):
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    model = dp.base_model()
    if epoch is None:
        return model
    from peft import PeftModel
    return dp.merge(PeftModel.from_pretrained(model, str(OUT/"checkpoints"/epoch),
                                               local_files_only=True).eval())


def plans(model, prompts, arm, label, progress):
    mode = {"T0": None, BASE: "base_guard_v2", T1: "clock_only", T3: "r2_guard_v2"}[arm]
    rows = []
    path = OUT / (label+".json")
    while len(rows) < len(prompts):
        chunk = prompts[len(rows):len(rows)+12]
        progress.update(operation=label, batch_size=len(chunk))
        generated = symbolic_batch(model, chunk, mode, progress)
        for p, row in zip(chunk, generated):
            polished = False
            if row["abc_valid"] and arm in (BASE, T3):
                updated = dp.polish(row, p["target_s"])
                assert updated["abc_valid"]
                polished = row["bpm"] != updated["bpm"]
                row["pre_polish_s"], row["pre_polish_bpm"] = row["T_abc"], row["bpm"]
                for k in ("stripped_abc", "T_abc", "bpm"):
                    row[k] = updated[k]
            intervention = (polished or row.get("outro_source") == "injected"
                            or row["end_reason"] == "aligned_abc_end")
            rows.append({**fields(p), **row, "arm": arm, "bpm_polished": polished,
                             "intervention": intervention})
        save(path, rows)
        progress.update(progress.n+len(generated), operation=label, arm_completed=len(rows),
                        abc_valid=sum(r["abc_valid"] for r in rows))
    return rows


def symbolic(panel):
    main = [p for p in panel if not p["is_pair"]]
    pairs = [p for p in panel if p["is_pair"]]
    assert len(main) == 24 and len(pairs) == 12
    progress = Progress("eval_symbolic", 3*len(main)+3*len(panel)+len(pairs))
    sweep, cached = {}, {}
    for epoch in ("epoch1", "epoch2", "epoch3"):
        progress.update(operation="load "+epoch)
        model = model_for(epoch)
        cached[epoch] = plans(model, main, T1, "sweep_"+epoch, progress)
        sweep[epoch] = summary(cached[epoch])
        save(OUT/"sweep.json", sweep)
        del model

    def rank(e):
        s = sweep[e]
        return (-s["within_5s_all"], -s["abc_valid_rate"],
                s["MAE_s"] if s["MAE_s"] is not None else float("inf"))

    best = min(sweep, key=rank)
    progress.update(operation="load base", best_epoch=best)
    model = model_for(None)
    scores = {k: plans(model, panel, k, k, progress) for k in ("T0", BASE)}
    del model
    model = model_for(best)
    scores[T1] = cached[best] + plans(model, pairs, T1, T1+"_pairs", progress)
    save(OUT/(T1+".json"), scores[T1])
    scores[T3] = plans(model, panel, T3, T3, progress)
    del model
    tables = dict(sweep=sweep, best_epoch=best, symbolic={}, by_bucket={}, by_group={}, pairs={})
    for arm, rows in scores.items():
        main = [r for r in rows if not r["is_pair"]]
        tables["symbolic"][arm] = summary(main)
        tables["by_bucket"][arm] = {str(b): summary([r for r in main if r["target_s"] == b])
                                    for b in BUCKETS}
        tables["by_group"][arm] = {g: summary([r for r in main if r["group"] == g])
                                   for g in ("qq_heldout", "rich_ood")}
        tables["pairs"][arm] = response(rows)
    save(OUT/"symbolic_summary.json", tables)
    return scores, tables


def run():
    import torch
    from r2_audio import evaluate
    panel = read(PROMPTS)
    scores, tables = symbolic(panel)
    gc.collect()
    torch.cuda.empty_cache()
    lookup = {p["id"]: p for p in panel if p["render_audio"]}
    jobs = [(lookup[r["id"]], r) for k in RENDER for r in scores[k] if r["render_audio"]]
    assert len(jobs) == 36
    jobs.sort(key=lambda pair: pair[1].get("T_abc", float("inf")))
    with dp.clean_pipeline() as pipe:
        renders, t4 = evaluate(pipe, jobs)
    tables["audio"] = {k: summary([r for r in renders if r["arm"] == k], "audio") for k in RENDER}
    tables["T4"] = {k: summary([r for r in t4 if r["arm"] == k], "t4") for k in (BASE, T3)}
    save(OUT/"eval_results.json", dict(status="ok", utc=utc(), comparison=tables,
         metrics=dict(intervention_rate="forced outro, forced ABC_END or changed BPM, all prompts",
                      natural_rates="valid natural outcomes divided by all prompts",
                      within="all assigned prompts, invalid and truncated outcomes are misses",
                      responsiveness="mean of valid pair slopes"),
         audio=renders, semantic_only=t4, flacs=sum(bool(x["rendered"]) for x in renders),
         scores={k: k+".json" for k in ARMS}))


if __name__ == "__main__":
    run()
