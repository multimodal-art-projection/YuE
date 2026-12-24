"""Streaming native two-voice ABC clock and pre-sampling guards."""
import re
from fractions import Fraction

import r2_common  # set up the checkout imports
import duration_planner as dp

SILENCE = (21162, 68088, 91681)
OUTRO = (60658, 4371, 56873)
OUTRO_LINE = re.compile(r"^% +outros?\b", re.I | re.M)
SILENCE_LINE = re.compile(r"^% +silence(?:d)?\b", re.I | re.M)


def clock(left):
    return f"% [left: {left}q]\n"


class R2ClockGuard:
    def __init__(self, target_s, mode):
        if mode not in ("clock_only", "base_guard_v2", "r2_guard_v2"):
            raise ValueError(mode)
        self.mode = mode
        self.guarded = mode != "clock_only"
        self.target_s = target_s
        self.header = []
        self.voice = self.error = self.outro_source = None
        self.partial = ""
        self.vocal = self.ins = self.meter_switches = self.injections = 0
        self.ready = self.paired = self.vocal_tie = False
        self.Q_target = self.Q_total = self.W_close = None
        self.elapsed_q = Fraction()
        self.meters = {}
        self.end_reason = None
        self.mask_counts = dict(abc_end=0, silence=0, outro=0)

    @property
    def seen_outro(self):
        return self.outro_source is not None

    @property
    def R(self):
        return self.Q_target - float(self.elapsed_q) if self.Q_target is not None else float("inf")

    def _line(self, line):
        self.ready = self.paired = False
        if len(self.header) < 8:
            self.header.append(line)
            if len(self.header) == 8:
                q = re.fullmatch(r"Q:1/4=([1-9]\d*)", self.header[4])
                if not q or not line.startswith("K:") or not self.header[2].startswith("M:"):
                    raise ValueError("bad native header")
                self.meters = dict.fromkeys(("Vocal", "Ins"), dp.meter_value(self.header[2][2:]))
                self.Q_target = self.target_s * int(q[1]) / 60.0
                self.Q_total = max(8, round(self.Q_target))
                self.W_close = min(32., .25 * self.Q_target)
                return True
            return False
        if line.startswith("% "):
            if OUTRO_LINE.match(line) and not self.seen_outro:
                self.outro_source = "natural"
            return False
        if line in ("V: Vocal", "V: Ins"):
            expected = "Vocal" if self.vocal == self.ins else "Ins"
            if self.voice or line[3:] != expected:
                raise ValueError(f"expected V: {expected}")
            self.voice = expected
            return False
        if not self.voice:
            raise ValueError("missing voice")
        if line.startswith("K:"):
            return False
        if line.startswith("M:"):
            self.meters[self.voice] = dp.meter_value(line[2:])
            return False
        bars = dp.count_bars(line)
        tied = line[:-1].rstrip().endswith("-")
        if self.voice == "Vocal":
            self.vocal += bars
            self.vocal_tie = tied
        else:
            self.ins += bars
            meter = self.meters["Ins"]
            if self.ins != self.vocal or meter != self.meters["Vocal"]:
                raise ValueError("voices differ in meter or measure count")
            self.meter_switches += int(self.active != meter)
            self.active = meter
            n, d = meter
            self.elapsed_q += Fraction(4 * n * bars, d)
            self.paired = True
            self.ready = not (self.vocal_tie or tied)
        self.voice = None
        return self.paired

    def feed(self, piece):
        """Consume generated text, returning a single forced run at a boundary."""
        if self.error:
            return ""
        self.partial += piece
        if "\n" not in piece:
            self.ready = False
            return ""
        suffix = ""
        try:
            while "\n" in self.partial:
                line, self.partial = self.partial.split("\n", 1)
                if not self._line(line.rstrip("\r")):
                    continue
                if len(self.header) == 8 and not self.paired:
                    self.active = self.meters["Ins"]
                if self.partial and self.mode != "base_guard_v2":
                    raise ValueError("token straddled an injection boundary")
                if self.mode != "base_guard_v2":
                    suffix = clock(max(0, round(self.Q_total - self.elapsed_q)))
                    self.injections += 1
                # A section without any following music is invalid. At expiry
                # close immediately, even if the final group crossed both thresholds.
                if (self.guarded and self.ready and not self.partial and not self.seen_outro
                        and 0 < self.R <= self.W_close / 2):
                    self.outro_source = "injected"
                    self.ready = False
                    suffix += "% outro\n"
            if self.partial:
                self.ready = False
        except (ValueError, OverflowError) as e:
            self.error = str(e)
            self.ready = False
        return suffix

    def mask_end(self, step, limit):
        return self.guarded and step < limit - 128 and (not self.ready or self.R > 8.)

    def force_end(self):
        return self.guarded and self.ready and self.R <= 0

    def bans(self):
        if not self.guarded or self.partial != "%":
            return ()
        if self.W_close is None or self.R > self.W_close:
            return SILENCE + OUTRO
        return SILENCE

    def mask(self, scores, step, limit):
        if self.mask_end(step, limit):
            scores[..., dp.ABC_END] = -float("inf")
            self.mask_counts["abc_end"] += 1
        banned = self.bans()
        if banned:
            scores[..., list(banned)] = -float("inf")
            self.mask_counts["silence"] += 1
            self.mask_counts["outro"] += int(len(banned) > len(SILENCE))

    def sampled_end(self, step, limit):
        safety = self.guarded and step >= limit - 128 and (not self.ready or self.R > 8.)
        self.end_reason = "safety_valve" if safety else "sampled_abc_end"

    def report(self):
        return dict(mode=self.mode, Q_target=self.Q_target, Q_total=self.Q_total,
                    elapsed_q=float(self.elapsed_q), clock_injections=self.injections,
                    meter_switches=self.meter_switches, bars=self.ins, mask_counts=self.mask_counts,
                    seen_outro=self.seen_outro, outro_source=self.outro_source, guard_error=self.error,
                    end_reason=self.end_reason or "token_limit", clean_end=self.ready)


class BaseBarGuardV2(R2ClockGuard):
    def __init__(self, target_s):
        super().__init__(target_s, "base_guard_v2")
