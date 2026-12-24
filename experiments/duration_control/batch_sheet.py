"""SheetSage2 default constrained decode with independent per-recording stop times."""

import time
from concurrent.futures import ThreadPoolExecutor

import torch


def key(state):
    return (
        bool(state.payload_count),
        state.in_shift,
        state.shift_run < 4,
        state.last_field_index,
        state.incomplete,
    )


@torch.inference_mode()
def generate(model, waveforms, durations):
    tok = model.tokenizer
    g = model.g
    prefix = tok.prompt_prefix(model.prompts)
    states = [g.PromptGrammarState(tok) for _ in waveforms]
    streams = [list(prefix) for _ in waveforms]
    active = list(range(len(streams)))
    ids = torch.tensor(streams, dtype=torch.long, device="cuda")
    masks = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        enc = []
        for i in range(0, len(waveforms), 2):
            batch = torch.stack(waveforms[i : i + 2]).pin_memory().cuda(non_blocking=True)
            enc.append(model.encode(batch))
        memory = torch.cat(enc)
        del enc, batch
        past = None
        for step in range(len(prefix), model.max_output_seq_len):
            logits, past = model.decode(memory, ids, use_cache=True, past_key_values=past)
            allowed = []
            for idx in active:
                state = states[idx]
                sig = key(state)
                if sig not in masks:
                    masks[sig] = state.allowed(logits.device)
                allowed.append(masks[sig])
            preds = logits[:, -1].float().masked_fill_(~torch.stack(allowed), -torch.inf).argmax(-1)
            keep = []
            for j, (idx, token) in enumerate(zip(active, preds.tolist())):
                streams[idx].append(token)
                if states[idx].update(token):
                    continue
                if (
                    tok.time_token_start <= token < tok.time_token_end
                    and tok.token_to_time_id(token) / tok.time_hz >= durations[idx]
                ):
                    streams[idx].append(tok.eos_token)
                    continue
                keep.append(j)
            if not keep:
                break
            ids = preds[:, None]
            if len(keep) != len(active):
                sel = torch.tensor(keep, device="cuda")
                memory = memory.index_select(0, sel)
                past = g.select_cache_batch(past, sel, len(active))
                ids = ids.index_select(0, sel)
                active = [active[j] for j in keep]
            if step % 1024 == 0:
                print("step", step, "active", len(active), time.time(), flush=True)
    for stream in streams:
        if stream[-1] != tok.eos_token:
            stream.append(tok.eos_token)
    return streams


def transcribe(model, metas):
    from sheetsage import export_one, song

    with ThreadPoolExecutor(3) as pool:
        waves, durations = zip(*pool.map(lambda m: song(model, m), metas))
        results = generate(model, waves, durations)
        return list(pool.map(lambda args: export_one(model, *args), zip(metas, durations, results)))
