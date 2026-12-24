"""QQ lyric cleaning, timing and reversible YuE2 duration labels."""

import re

STAMP = re.compile(r"\[(\d+):([0-5]?\d(?:\.\d+)?)\]")
HEADER = re.compile(r"\[(?:ti|ar|al|by|offset|id|length|tool|ve|au):[^\]]*\]", re.I)
CREDIT = re.compile(
    r"^(?:(?:作?[词曲詞]|作词作曲|词曲|編曲|编曲|演唱|原唱|制作[人]?|监制|混音|录音|母带|和声|吉他|贝斯|钢琴|鼓|策划|统筹|出品[人]?|发行|音乐制作|词作者|曲作者|翻唱|人声|配唱|制作公司|编写|作詞|OP|SP|Producer|Lyrics?|Composer|Arranger|Music|Written by|Vocals?|Mixed by|Mastered by)(?:\s*[/&、]\s*[^:：]{1,10})?\s*(?:[（(][^）)]*[）)])?\s*[:：]|(?:written|composed|produced|arranged|lyrics|music)\s+by\b|未经|本歌曲|此歌曲|本作品|版权所有|QQ音乐)",
    re.I,
)


def clean_lrc(text, title, singers):
    if not isinstance(text, str):
        return []
    result = []
    for raw in text.splitlines():
        raw = HEADER.sub("", raw).strip()
        times = STAMP.findall(raw)
        line = re.sub(r"<\d+:\d+(?:\.\d+)?>", "", STAMP.sub("", raw)).strip("\ufeff \t")
        if not times or not line or CREDIT.match(line) or not re.search(r"\w", line):
            continue
        pieces = re.split(r"\s+[-–—]\s+", line)
        if len(pieces) > 1 and (
            not result or title and title in line or any(s and s in line for s in singers)
        ):
            continue
        for minute, sec in times:
            result.append(dict(t=60 * int(minute) + float(sec), text=line))
    return sorted(result, key=lambda x: x["t"])


def metadata(row, raw):
    def values(field):
        return [
            str(d["value"]).strip()
            for d in ((raw.get("info") or {}).get(field, {}) or {}).get("content", [])
            if d.get("value")
        ]

    languages = values("lan")
    if any("纯音乐" in name for name in languages):
        return None, "instrumental"
    track = raw.get("track_info") or {}
    title = track.get("title") or ""
    people = track.get("singer") or []
    names = [s.get("name", "") for s in people]
    ids = [str(s["id"]) for s in people if s.get("id") not in (None, "", 0, "0")]
    lyric = (raw.get("lyric") or {}).get("lyric") or {}
    lines = clean_lrc(lyric.get("lyric") if isinstance(lyric, dict) else lyric, title, names)
    if len(lines) < 4:
        return None, "few_lyrics"
    return dict(
        **row,
        title=title,
        singer_ids=ids,
        singer_names=names,
        genre=values("genre"),
        lan=languages,
        lrc_lines=lines,
    ), None


import bisect
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "skills/yue2-music/scripts"))
sys.path.insert(0, str(REPO / "src"))
from abc_tools import AbcError, parse_abc
from yue2.protocol import SongRequest

LANGUAGES = {
    "国语": "Mandarin",
    "普通话": "Mandarin",
    "中文": "Mandarin",
    "华语": "Mandarin",
    "粤语": "Cantonese",
    "英语": "English",
    "英文": "English",
    "日语": "Japanese",
    "韩语": "Korean",
    "法语": "French",
    "德语": "German",
    "西班牙语": "Spanish",
    "闽南语": "Hokkien",
    "意大利语": "Italian",
    "俄语": "Russian",
    "泰语": "Thai",
}
SCHEMA = dict(
    prompt="{native_full_instruction}\n[Duration]\n{target_s}s\n[Tags]\n{tags}\n[Lyrics]\n{lyrics}\n",
    tags="{language}, {genre_or_rich_tags}, {bpm} BPM, {meter}",
    target_s="round(T_abc), exact quarter notes * 60 / Q, nearest integer ties to even",
    budget="% [budget: total={total_bars}, {section}={bars}, ...]",
    sections="% {native_name} [{completed_bars_before_section}/{total_bars}]",
    meter="initial M:",
    bpm="actual ABC Q:1/4; original request retained separately",
    vanilla="native full SongRequest.text() and original ABC, no duration or budget annotations",
)
COUNT = re.compile(r"^(% .+?) \[\d+/\d+\]$", re.M)
BUDGET = re.compile(r"^% \[budget: total=\d+[^\n]*\]\n", re.M)
DURATION = re.compile(r"^\[Duration\]\n\d+s\n", re.M)


def strip_labels(prompt, abc):
    return DURATION.sub("", prompt, count=1), COUNT.sub(r"\1", BUDGET.sub("", abc, count=1))


def align(lines, structure):
    intervals = []
    for row in structure.splitlines():
        start, end, name = row.split(maxsplit=2)
        intervals.append(
            (float(start), float(end), name.strip().strip("[]").replace("_", " ").title())
        )
    times = [v[0] for v in intervals]
    if times != sorted(times):
        raise ValueError("nonmonotone section times")
    blocks = []
    previous = None
    for line in lines:
        j = bisect.bisect_right(times, line["t"]) - 1
        label = intervals[j][2] if j >= 0 and line["t"] < intervals[j][1] else None
        if j != previous or not blocks or label != blocks[-1][0]:
            blocks.append((label, []))
        blocks[-1][1].append(line["text"])
        previous = j
    lyrics = "\n\n".join((f"[{label}]\n" if label else "") + "\n".join(body) for label, body in blocks)
    return lyrics, intervals, sum(len(body) for name, body in blocks if not name)


def format_plan(abc, tags, lyrics):
    score = parse_abc(abc)
    voice = score.voices["Vocal"]
    seconds = voice.time * 60 / score.bpm
    lines = abc.splitlines(keepends=True)
    meter = lines[2][2:].strip()
    total = len(voice.bars)
    pos = 0
    sections = []
    for i, line in enumerate(lines):
        if line.startswith("% "):
            name = line[2:].strip()
            section = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "_", name.lower()).strip("_") or "unnamed"
            sections.append((section, pos))
            lines[i] = line.rstrip("\r\n") + f" [{pos}/{total}]" + line[len(line.rstrip("\r\n")) :]
        elif score.music_lines.get(i) == "Vocal":
            for bar in line.strip()[:-1].split("|"):
                rest = re.fullmatch("Z([234])", bar.strip())
                pos += int(rest[1]) if rest else 1
    assert pos == total
    if not sections or sections[0][1]:
        sections.insert(0, ("unlabeled", 0))
    counts = Counter()
    breakdown = []
    for (name, start), (_, end) in zip(sections, sections[1:] + [("", total)]):
        counts[name] += end - start
        breakdown.append(dict(name=name, start_bar=start, bars=end - start))
    assert sum(counts.values()) == total
    budget = ", ".join([f"total={total}"] + [f"{k}={v}" for k, v in counts.items()])
    lines.insert(8, "% [budget: " + budget + "]\n")
    annotated = "".join(lines)
    style = ", ".join([*dict.fromkeys(x for x in tags if x), f"{score.bpm} BPM", meter])
    vanilla = SongRequest(style=style, lyrics=lyrics).text()
    prompt = vanilla.replace("[Tags]\n", f"[Duration]\n{round(seconds)}s\n[Tags]\n", 1)
    p, restored = strip_labels(prompt, annotated)
    assert p == vanilla and restored == abc and parse_abc(restored) == score
    return dict(
        prompt=prompt,
        abc=annotated,
        tags=style,
        seconds=float(seconds),
        exact_seconds=str(seconds),
        target_s=round(seconds),
        bpm=score.bpm,
        meter=meter,
        total_bars=total,
        sections=breakdown,
        budget=dict(counts),
        key=lines[7][2:].strip(),
        vanilla=False,
    )


def qq(meta, result):
    base = dict(
        source="qq",
        id=meta["id"],
        part=meta["part"],
        audio_seconds=meta["seconds"],
        singer_ids=meta["singer_ids"],
        audio_bucket=meta["bucket"],
        warnings=result["warnings"],
    )
    if not result["abc"]:
        return dict(**base, valid=False, reason="no_abc", detail=result["abc_error"])
    lyrics, intervals, unmapped = align(meta["lrc_lines"], result["labs"].get("structure", ""))
    tags = [LANGUAGES.get(x, x) for x in meta["lan"]] + meta["genre"]
    try:
        row = format_plan(result["abc"], tags, lyrics)
    except AbcError as exc:
        return dict(**base, valid=False, reason="parse", detail=str(exc))
    error = abs(row["seconds"] - meta["seconds"]) / meta["seconds"]
    return dict(
        **base,
        **row,
        valid=error <= 0.08,
        reason=None if error <= 0.08 else "duration",
        abs_err_pct=error * 100,
        intervals=intervals,
        unmapped_lines=unmapped,
    )


def hindsight(plan):
    base = dict(
        source="hindsight",
        id=plan["id"],
        template=plan["template"],
        seed=plan["seed"],
        requested_tags=plan["style"],
        n_lines=plan["n_lines"],
    )
    if plan["truncated"]:
        return dict(**base, valid=False, reason="truncated")
    try:
        row = format_plan(plan["abc"], plan["rich_tags"], plan["lyrics"])
    except AbcError as exc:
        return dict(**base, valid=False, reason="parse", detail=str(exc))
    return dict(**base, **row, valid=True, reason=None)
