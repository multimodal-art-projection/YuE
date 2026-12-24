"""Clock events are emitted after the native token that owns the boundary."""
import re
from fractions import Fraction

import r3_common
import duration_planner as dp
from r2_guard import OUTRO, SILENCE, R2ClockGuard


def budget(q):
    return f"% [budget: {q}q]\n"


def inline(q):
    return f" [left={q}q]"


def closing(q):
    return "%" + inline(q) + "\n"


def outro(q):
    return "%" + inline(q) + " outro\n"


class R3ClockGuard(R2ClockGuard):
    """Keep native text in the parser. Never feed a prefilled clock back as music."""

    def __init__(self, target_s, mode="clock_only"):
        if mode not in ("clock_only", "r3_guard_v2"):
            raise ValueError(mode)
        super().__init__(target_s, "clock_only")
        self.mode = mode
        self.guarded = mode == "r3_guard_v2"
        self.after_close = self.open_tie = False
        self.skipped_ties = 0
        self.event = None
        self.tempo = self.unit = None

    @property
    def R(self):
        return self.Q_total - self.elapsed_q if self.Q_total is not None else float("inf")

    @property
    def left(self):
        return max(0, round(self.R))

    def _emit(self, event, text):
        self.event = event
        self.injections += 1
        return text

    def _consume(self, line):
        if len(self.header) < 8:
            if not super()._line(line):
                return ""
            self.tempo = int(self.header[4].split("=")[1])
            self.unit = Fraction(self.header[3][2:])
            self.active = self.meters["Ins"]
            self.Q_total = round(Fraction(self.target_s * self.tempo, 60))
            self.W_close = min(32, self.Q_total / 4)
            return self._emit("budget", budget(self.Q_total))
        # Count expanded bars in quarter notes, independently of note unit L.
        # Native scoring accepts only header L/Q. Streaming can also track a
        # new tempo by carrying the unspent time at the new quarter-note rate.
        if line.startswith(("L:", "Q:")):
            self.ready = False
            if line.startswith("L:"):
                self.unit = Fraction(line[2:])
            else:
                match = re.fullmatch(r"Q:1/4=([1-9]\d*)", line)
                if not match:
                    raise ValueError("invalid quarter tempo")
                tempo = int(match[1])
                self.Q_total = self.elapsed_q + self.R * Fraction(tempo, self.tempo)
                self.tempo = tempo
            return ""
        if not super()._line(line):
            return ""
        self.open_tie = not self.ready
        if not self.ready or not 0 <= self.R <= 16:
            return ""
        if self.guarded and not self.seen_outro and 0 < self.R <= self.W_close / 2:
            self.ready = False
            self.outro_source = "injected"
            return self._emit("outro", outro(self.left))
        self.after_close = True
        return self._emit("closing", closing(self.left))

    def feed(self, piece):
        self.event = None
        if self.error or not piece:
            return ""
        just_closed, self.after_close = self.after_close, False
        if not self.partial and piece == "%" and self.Q_total is not None:
            self.partial = "%"
            self.ready = False
            if self.open_tie:
                self.skipped_ties += 1
            elif not just_closed:
                return self._emit("section", inline(self.left))
            return ""
        self.partial += piece
        self.ready = False
        try:
            while "\n" in self.partial:
                line, self.partial = self.partial.split("\n", 1)
                forced = self._consume(line.rstrip("\r"))
                if forced:
                    if self.partial:
                        raise ValueError("BPE token crosses clock boundary")
                    return forced
            if self.partial:
                self.ready = False
        except (ValueError, OverflowError, ZeroDivisionError) as exc:
            self.error, self.ready = str(exc), False
        return ""

    def mask_end(self, step, limit):
        return self.guarded and (not self.ready or self.R > 8)

    def sampled_end(self, step, limit):
        self.end_reason = "sampled_abc_end"

    def report(self):
        result = super().report()
        if self.Q_total is not None and isinstance(self.Q_total, Fraction):
            result["Q_total"] = float(self.Q_total)
        return {**result, "tie_section_skips": self.skipped_ties}
