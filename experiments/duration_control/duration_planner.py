"""Duration-control inference for the native YuE2 two-voice ABC dialect."""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "skills/yue2-music/scripts"))
sys.path.insert(0, str(REPO / "src"))
from abc_tools import AbcError, meter_value, parse_abc
from yue2.protocol import (
    ABC_END, ABC_START, CONTEXT, EOD, INSTRUCTIONS, GenerationConfig, SongRequest, token_prefixes,
)

ROOT = Path("/workspace/yue2-exp")
HUB = Path("/workspace/hf_cache/hub")
MODEL = HUB / "models--m-a-p--YuE2-3B/snapshots/8f24312f187763b9854adeec87e437e2b03bbff1"
VAE = HUB / "models--m-a-p--YuE2-Vae/snapshots/9a63959a7e34304bd31ef7bf9940ba03ee978c51"
ADAPTERS = ROOT / "checkpoints/plan_lora_qq2610_v1"
PROMPTS = Path(__file__).with_name("eval_prompts_v1.json")
ABC = GenerationConfig().abc
BUDGET = "% [budget: total="
SECTION = re.compile(r"% [a-zA-Z][a-zA-Z0-9_-]* ")
COUNTER = re.compile(r"^(% [^\r\n]+?) \[\d+/\d+\](?=\r?$)", re.M)
BUDGET_LINE = re.compile(r"^% \[budget:[^\r\n]*\][ \t]*(?:\r?\n|$)", re.M)


def _clean(text):
    return COUNTER.sub(r"\1", BUDGET_LINE.sub("", text))


def _strip_and_parse(text):
    before = parse_abc(text)
    clean = _clean(text)
    after = parse_abc(clean) if text != clean else before
    if before.voices != after.voices or before.unit != after.unit or before.bpm != after.bpm:
        raise AbcError("Annotation removal changed the musical score")
    return clean, after


def strip_duration_annotations(abc_text):
    return _strip_and_parse(abc_text)[0]


def rest_bars(voice):
    """No sounding note anywhere in the bar. Count tied notes crossing barlines."""
    silent = set()
    i = 0
    for bar, (start, length, _) in enumerate(voice.bars):
        while i < len(voice.notes) and sum(voice.notes[i][::2]) <= start:
            i += 1
        if i == len(voice.notes) or voice.notes[i][0] >= start + length:
            silent.add(bar)
    return silent


def describe(raw, **diagnostics):
    try:
        clean, score = _strip_and_parse(raw)
    except ValueError as exc:
        return dict(raw_abc=raw, stripped_abc=_clean(raw), abc_valid=False,
                    error=str(exc), diagnostics=diagnostics)
    vocal, ins = score.voices["Vocal"], score.voices["Ins"]
    n = len(vocal.bars)
    vr, ir = rest_bars(vocal), rest_bars(ins)
    return dict(raw_abc=raw, stripped_abc=clean, abc_valid=True, bpm=score.bpm,
                T_abc=float(vocal.time * 60 / score.bpm), bars=n, unit=str(score.unit),
                meter=clean.splitlines()[2][2:], rest_ratio=len(vr & ir) / n,
                vocal_rest_ratio=len(vr) / n, ins_rest_ratio=len(ir) / n,
                diagnostics=diagnostics)


def polish(t2, target_s):
    """T3 inherits T2 failures. Only the initial integer tempo can change."""
    if not t2["abc_valid"]:
        return {**t2, "diagnostics": {"source": "T2", "skipped": "invalid T2"}}
    text, seconds, bpm = t2["stripped_abc"], t2["T_abc"], t2["bpm"]
    new = bpm
    if abs(seconds - target_s) > 1.5:
        new = max(round(bpm * .95), min(round(bpm * 1.05), round(bpm * seconds / target_s)))
        new = max(60, min(180, new))
    text = re.sub(r"^Q:1/4=\d+", f"Q:1/4={new}", text, count=1, flags=re.M)
    return describe(text, source="T2", original_bpm=bpm, new_bpm=new, original_T_abc=seconds)


def vanilla(p, abc=None):
    return SongRequest(style=f"{p['style']}, {p['target_s']}s song", lyrics=p["lyrics"],
                       seed=p["seed"], abc=abc, id=p["id"])


def prefix(p, tokenizer, tier):
    if tier == "T0":
        return token_prefixes(vanilla(p), tokenizer)
    if tier not in ("T1", "T2"):
        raise ValueError(tier)
    text = (f"{INSTRUCTIONS['full']}\n[Duration]\n{p['target_s']}s\n"
            f"[Tags]\n{p['style']}\n[Lyrics]\n{p['lyrics']}\n")
    return [EOD] + tokenizer.encode(text) + [ABC_START]


def base_model():
    import torch
    from yue2.modeling_yue2 import YuE2ForCausalLM
    return YuE2ForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True
    ).eval().cuda()


def attach(model, epoch):
    from peft import PeftModel
    return PeftModel.from_pretrained(model, str(ADAPTERS / epoch), local_files_only=True).eval()


def merge(adapter):
    from yue2.modeling_yue2 import YuE2ForCausalLM
    model = adapter.merge_and_unload().eval()
    if not isinstance(model, YuE2ForCausalLM) or any(hasattr(m, "lora_A") for m in model.modules()):
        raise RuntimeError("PEFT did not restore native AR layers")
    return model


def clean_pipeline():
    from yue2.pipeline import YuE2Pipeline
    return YuE2Pipeline(MODEL, VAE, backend="torch", resident_models=True, device="cuda",
                        verify_hashes=False, progress=False, memory_budget_gib=29)


def admit(model, prefixes, max_tokens):
    from yue2.batching import batch_memory_estimate
    for size in range(len(prefixes), 0, -1):
        group = prefixes[:size]
        if max(map(len, group)) + max_tokens > CONTEXT:
            raise ValueError("Requested generation exceeds CONTEXT")
        estimate = batch_memory_estimate(model, group, max_tokens)
        if estimate["allowed"]:
            return size, estimate
    raise MemoryError(f"Even one sequence fails AR admission: {estimate}")


def native_rows(model, prefixes, sampling, seeds, phase, callback=None):
    from yue2.batching import generate_tokens_batch
    from yue2.sampling import generate_tokens
    if len(prefixes) == 1:
        return [generate_tokens(model, prefixes[0], sampling, seeds[0], phase,
                                on_token=callback, use_cuda_graph=True)]
    return generate_tokens_batch(model, prefixes, sampling, seeds, phase, on_token=callback)


def count_bars(line):
    # Same native measure expansion as abc_tools.parse, independent of L:.
    if not line.endswith("|"):
        raise AbcError("Music line lacks a final barline")
    count = 0
    for body in line[:-1].split("|"):
        body = body.strip()
        if not body:
            raise AbcError("Empty measure")
        rest = re.fullmatch(r"Z([2-4])", body)
        count += int(rest[1]) if rest else 1
    if not 1 <= count <= 4:
        raise AbcError(f"Unexpected expanded group size {count}")
    return count


class BarGuard:
    """Track paired groups as lines finish, including compressed rests and M:/K: changes."""

    def __init__(self, target_s):
        self.target_s = target_s
        self.header = []
        self.partial = ""
        self.target = None
        self.voice = None
        self.vocal = self.ins = self.completed = 0
        self.ready = self.vocal_tie = False
        self.error = None
        self.counters = []
        self.totals = []
        self.after_budget = False

    def line(self, line):
        self.ready = False
        if len(self.header) < 8:
            self.header.append(line)
            if len(self.header) == 8:
                m, q = self.header[2], self.header[4]
                if not m.startswith("M:") or not re.fullmatch(r"Q:1/4=[1-9]\d*", q):
                    raise AbcError("Unrecognized M: or Q: header")
                n, d = meter_value(m[2:])
                bpm = int(q.split("=")[1])
                self.target = max(4, round(self.target_s * bpm / (60.0 * (4 * n / d))))
            return
        if line.startswith("% "):
            return
        if line in ("V: Vocal", "V: Ins"):
            expected = "V: Vocal" if self.ins == self.vocal else "V: Ins"
            if self.voice or line != expected:
                raise AbcError(f"Unpaired voice, expected {expected}")
            self.voice = line[3:]
            return
        if self.voice and line.startswith(("M:", "K:")):
            return
        bars = count_bars(line)
        if self.voice == "Vocal":
            self.vocal += bars
            self.vocal_tie = line[:-1].rstrip().endswith("-")
        elif self.voice == "Ins":
            self.ins += bars
            if self.ins != self.vocal:
                raise AbcError("Unequal Vocal/Ins group sizes")
            self.completed = self.ins
            self.ready = not self.vocal_tie and not line[:-1].rstrip().endswith("-")
        else:
            raise AbcError("Missing voice label")
        self.voice = None

    def feed(self, piece):
        lines = (self.partial + piece).split("\n")
        self.partial = lines.pop()
        for line in lines:
            if not self.error:
                try:
                    self.line(line.rstrip("\r"))
                except ValueError as exc:
                    self.error = str(exc)
        if self.partial:
            self.ready = False

    def observe(self, token, tokenizer):
        self.after_budget = False
        self.feed(tokenizer.decode([token]))
        if self.target is None or self.error:
            return []
        if self.partial == BUDGET:
            suffix = str(self.target)
            self.totals.append(self.target)
            self.after_budget = True
        elif token == 508 and SECTION.fullmatch(self.partial[:-1]):
            suffix = f"{self.completed}/{self.target}]\n"
            self.counters.append([self.completed, self.target])
        else:
            return []
        self.feed(suffix)
        return tokenizer.encode(suffix)

    def force_end(self):
        return self.ready and self.target is not None and self.completed >= self.target

    def mask_end(self, step, limit):
        return step < limit - 128 and (
            self.target is None or self.completed < max(4, self.target - 2) or not self.ready
        )

    def report(self):
        return dict(header=self.header, target_bars=self.target, completed_aligned_bars=self.completed,
                    bars_vocal=self.vocal, bars_ins=self.ins, clean_end=self.ready,
                    counter_injections=self.counters, budget_injections=self.totals, guard_error=self.error)


def inject(graph, row, pos, ids):
    """Append one forced BPE run to a row's actual KV slots. Keep graph addresses stable."""
    import torch
    from yue2.modeling_yue2 import StaticKVCache

    class RowCache(StaticKVCache):
        def __init__(self):
            # StaticKVCache uses [B,H,T,D]. GraphAR owns [B,T,H,D] backing storage.
            self.key_cache = [k[row:row+1].transpose(1, 2) for k in graph.keys]
            self.value_cache = [v[row:row+1].transpose(1, 2) for v in graph.values]
            self.num_layers = len(self.key_cache)
            self.max_seq_len = graph.capacity
            self._seen_tokens = pos

    cache = RowCache()
    if pos + len(ids) > min(CONTEXT, graph.capacity):
        raise ValueError("Injection would overflow static KV")
    output = graph.model(torch.tensor([ids], device=graph.device), past_key_values=cache,
                         use_cache=True, logits_to_keep=1)
    if cache.get_seq_length() != pos + len(ids):
        raise RuntimeError("Incremental prefill did not consume all forced tokens")
    graph.positions[row].add_(len(ids))
    return output.logits[0, -1]


def controlled_rows(model, tokenizer, prompts, prefixes, callback=None):
    import torch
    from yue2.batching import BatchGraphAR
    from yue2.cuda_graph import GraphAR
    from yue2.sampling import distribution

    size = len(prompts)
    guards = [BarGuard(p["target_s"]) for p in prompts]
    ids = [[] for p in prompts]
    rng = [torch.Generator(device="cuda").manual_seed(p["seed"]) for p in prompts]
    stops = [None] * size
    injected = [0] * size
    started = time.monotonic()
    # Keep the full native sampling allowance separate from forced suffixes.
    capacity = CONTEXT - max(map(len, prefixes))
    if capacity < ABC.max_tokens:
        raise ValueError("Insufficient context for native sampling allowance")
    graph_type = BatchGraphAR if size > 1 else GraphAR
    with torch.inference_mode():
        graph = graph_type(model, prefixes, capacity)
        try:
            logits = graph.prefill()
            digits = [tokenizer.encode(str(i))[0] for i in range(10)]
            for step in range(ABC.max_tokens):
                tokens = [0] * size
                pending = {}
                for row, guard in enumerate(guards):
                    if stops[row]:
                        continue
                    if guard.force_end():
                        stops[row] = "aligned_abc_end"
                        tokens[row] = ABC_END
                        continue
                    scores = logits[row:row+1]
                    if guard.mask_end(step, ABC.max_tokens):
                        scores[:, ABC_END] = -torch.inf
                    if guard.after_budget:
                        # Do not let a sampled continuation extend total=12 into total=123.
                        scores[:, digits] = -torch.inf
                    scores = distribution(scores, ABC, ids[row], step, "abc")
                    token = int(torch.multinomial(scores.softmax(-1), 1, generator=rng[row]).item())
                    tokens[row] = token
                    if token == ABC_END:
                        stops[row] = "sampled_abc_end" if guard.ready else "safety_valve"
                        continue
                    ids[row].append(token)
                    forced = guard.observe(token, tokenizer)
                    if forced:
                        pos = len(prefixes[row]) + len(ids[row])
                        if pos + len(forced) + ABC.max_tokens - step - 1 > CONTEXT:
                            raise ValueError("Forced tokens would exhaust remaining generation context")
                        pending[row] = (pos, forced)
                        ids[row].extend(forced)
                        injected[row] += len(forced)
                if callback:
                    callback("abc", sum(t != 0 for t in tokens))
                if all(stops) or step == ABC.max_tokens - 1:
                    break
                if size == 1:
                    logits = graph.step(tokens[0])
                else:
                    logits = graph.step_batch(torch.tensor(tokens, device=graph.device)[:, None])
                for row, (pos, forced) in pending.items():
                    logits[row].copy_(inject(graph, row, pos, forced))
        finally:
            graph.close()
    elapsed = time.monotonic() - started
    throughput = sum(map(len, ids)) / elapsed
    return [
        (seq, dict(**g.report(), end_reason=stop or "token_limit", injected_tokens=extra,
                   output_tokens=len(seq) + int(bool(stop)), batch_size=size,
                   execution="GraphAR+StaticKVCache" if size == 1 else "BatchGraphAR+StaticKVCache",
                   seconds=elapsed, batch_tok_s=throughput), stop is None)
        for seq, g, stop, extra in zip(ids, guards, stops, injected)
    ]
