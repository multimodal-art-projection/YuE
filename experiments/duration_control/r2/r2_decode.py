"""Batched graph AR, with native row RNGs, clock prefill and T4 cuts."""
import math
import time

import r2_common
import duration_planner as dp
from r2_guard import BaseBarGuardV2, R2ClockGuard
from r2_protocol import describe, prompt_ids, tokenizer


def frame_limits(t):
    margin = min(6., .05*t)
    return math.ceil((48000*(t-margin)+64)/1920), math.floor((48000*(t+margin)+64)/1920)


def guarded_rows(model, prompts, prefixes, mode, capacity, progress=None, semantic=None):
    """One host synchronization per sample step, one KV prefill per forced run."""
    import torch
    from yue2.batching import BatchGraphAR
    from yue2.cuda_graph import GraphAR
    from yue2.protocol import MUSIC_END
    from yue2.sampling import distribution

    start = time.monotonic()
    n = len(prompts)
    t4 = semantic is not None
    phase, sampling = ("semantic", semantic) if t4 else ("abc", dp.ABC)
    limit = capacity if t4 else sampling.max_tokens
    tok = tokenizer()
    if t4:
        windows = [frame_limits(p["T_abc"]) for p in prompts]
    else:
        guards = [(BaseBarGuardV2(p["target_s"]) if mode == "base_guard_v2"
                   else R2ClockGuard(p["target_s"], mode)) for p in prompts]
    random = [torch.Generator(device="cuda").manual_seed(p["seed"]) for p in prompts]
    sequences = [[] for _ in prompts]
    forced_tokens = [0]*n
    stops = [None]*n
    pieces = {}
    suffixes = {}
    with torch.inference_mode():
        graph = (BatchGraphAR if n > 1 else GraphAR)(model, prefixes, capacity)
        try:
            logits = graph.prefill()
            for step in range(limit):
                active, draws = [], []
                tokens = [0]*n
                pending = {}
                for i in range(n):
                    if stops[i]:
                        continue
                    scores = logits[i:i+1]
                    if t4:
                        lo, hi = windows[i]
                        if step >= hi:
                            tokens[i] = MUSIC_END
                            stops[i] = "forced_music_end"
                            continue
                        if step < lo:
                            scores[:, MUSIC_END] = -torch.inf
                    else:
                        g = guards[i]
                        if g.force_end():
                            tokens[i] = dp.ABC_END
                            g.end_reason = stops[i] = "aligned_abc_end"
                            continue
                        g.mask(scores, step, limit)
                    filtered = distribution(scores, sampling, sequences[i], step, phase)
                    active.append(i)
                    draws.append(torch.multinomial(filtered.softmax(-1), 1,
                                                   generator=random[i]).reshape(()))
                if not active:
                    break
                sampled = torch.stack(draws).tolist()
                for i, t in zip(active, sampled):
                    tokens[i] = t
                    if t4:
                        if t == MUSIC_END:
                            stops[i] = "sampled_music_end"
                        else:
                            sequences[i].append(t)
                        continue
                    g = guards[i]
                    if t == dp.ABC_END:
                        g.sampled_end(step, limit)
                        stops[i] = g.end_reason
                        continue
                    sequences[i].append(t)
                    if t not in pieces:
                        pieces[t] = tok.decode([t])
                    suffix = g.feed(pieces[t])
                    if suffix:
                        if suffix not in suffixes:
                            suffixes[suffix] = tok.encode(suffix)
                        ids = suffixes[suffix]
                        pos = len(prefixes[i]) + len(sequences[i])
                        if pos + len(ids) + limit - step - 1 > graph.capacity:
                            raise ValueError("forced prefill would exhaust graph capacity")
                        pending[i] = pos, ids
                        sequences[i].extend(ids)
                        forced_tokens[i] += len(ids)
                if progress:
                    progress.tokens += len(active)
                    if step % 32 == 0 and time.time()-progress.last >= 5:
                        progress.update(batch_size=n, active_rows=len(active),
                                        batch_step=step, batch_tok_s=sum(map(len, sequences)) /
                                        (time.monotonic()-start))
                if all(stops) or step+1 == limit:
                    break
                if n > 1:
                    logits = graph.step_batch(torch.tensor(tokens, device=graph.device)[:, None])
                else:
                    logits = graph.step(tokens[0])
                for i, (pos, ids) in pending.items():
                    logits[i].copy_(dp.inject(graph, i, pos, ids))
        finally:
            graph.close()
    if t4:
        return [dict(semantic_frames=len(s), end_reason=stop, min_frames=lo, max_frames=hi,
                     T_audio=(1920*len(s)-64)/48000, truncated=not stop,
                     screened=bool(stop and lo <= len(s) <= hi))
                for s, stop, (lo, hi) in zip(sequences, stops, windows)]
    return [(s, dict(**g.report(), forced_tokens=k, tokens=len(s)), stop is None)
            for s, g, k, stop in zip(sequences, guards, forced_tokens, stops)]


def symbolic_batch(model, group, mode, progress):
    tok = tokenizer()
    prefixes = [prompt_ids(p, tok, mode in ("clock_only", "r2_guard_v2")) for p in group]
    # At most one fallback outro for base. Allow a full native ABC token budget
    # plus a separate clock allowance even for highly compressed rest groups.
    extra = {None: 0, "base_guard_v2": 8, "clock_only": 6144, "r2_guard_v2": 6144}[mode]
    capacity = dp.ABC.max_tokens + extra
    n, _ = dp.admit(model, prefixes, capacity)
    group, prefixes = group[:n], prefixes[:n]
    if mode is None:
        generated = dp.native_rows(model, prefixes, dp.ABC, [p["seed"] for p in group],
                                   "abc", progress.tick)
        generated = [(s, dict(tokens=len(s), end_reason="token_limit" if tr else "sampled_abc_end"),
                      tr) for s, timing, tr in generated]
    else:
        generated = guarded_rows(model, group, prefixes, mode, capacity, progress)
    return [describe(tok.decode(ids), tr, **info) for ids, info, tr in generated]
