"""Native YuE2 plan() via the repository's concurrent phase-restricted vLLM worker."""

import json
import random
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from stream_qq import ROOT, save

B = ROOT / "hindsight"
RAW = ROOT / "plans"
SEED = 20261224
GENRES = [
    "indie pop",
    "dream pop",
    "folk rock",
    "neo soul",
    "country",
    "synthpop",
    "funk",
    "alt rock",
    "R&B",
    "jazz ballad",
    "disco",
    "bluegrass",
    "city pop",
    "bossa nova",
    "acoustic folk",
    "electropop",
    "trip hop",
    "soul",
    "pop punk",
    "blues",
    "reggae",
]
TIMBRES = [
    "piano",
    "electric guitar",
    "acoustic guitar",
    "rhodes",
    "saxophone",
    "synth bass",
    "strings",
    "drum machine",
    "flute",
    "upright bass",
    "violin",
    "brushed drums",
    "pipa",
    "erhu",
    "hammond organ",
    "mandolin",
    "trumpet",
    "banjo",
    "guzheng",
    "cello",
]
MOODS = [
    "wistful",
    "joyful",
    "playful",
    "dreamy",
    "restless",
    "intimate",
    "defiant",
    "tender",
    "urgent",
    "bittersweet",
    "sunny",
    "serene",
    "triumphant",
    "nostalgic",
    "melancholic",
]
# Each template has a distinct lyric refrain, language, scene, and song form.
SCENES = [
    ("morning train", "platform", "ticket", "hills", "早班车", "站台", "车票", "群山"),
    ("summer fair", "carousel", "ribbon", "fields", "夏日集市", "旋转木马", "丝带", "麦田"),
    ("harbor light", "pier", "postcard", "waves", "港湾的灯", "码头", "明信片", "海浪"),
    ("winter moon", "balcony", "scarf", "clouds", "冬夜的月", "阳台", "围巾", "云层"),
    ("old café", "window", "letter", "streets", "旧咖啡馆", "窗边", "来信", "长街"),
    ("desert sky", "crossroads", "map", "dunes", "沙漠星空", "路口", "地图", "沙丘"),
    ("garden gate", "orchard", "flower", "trees", "花园的门", "果园", "花朵", "树林"),
    ("neon sign", "corner", "photograph", "rooftops", "霓虹灯", "街角", "照片", "屋顶"),
    ("autumn rain", "footbridge", "umbrella", "rivers", "秋雨", "小桥", "雨伞", "河流"),
    ("midnight bus", "station", "backpack", "tunnels", "午夜巴士", "车站", "背包", "隧道"),
    ("lighthouse", "shore", "shell", "boats", "灯塔", "岸边", "贝壳", "小船"),
    ("spring breeze", "courtyard", "kite", "alleys", "春风", "小院", "风筝", "小巷"),
    ("evening star", "meadow", "lantern", "pines", "暮星", "草地", "灯笼", "松林"),
    ("last dance", "hallway", "record", "rooms", "最后的舞", "走廊", "唱片", "房间"),
    ("blue dawn", "riverbank", "pencil", "bridges", "蓝色黎明", "河岸", "铅笔", "桥梁"),
    ("silver frost", "doorway", "sweater", "mountains", "银霜", "门口", "毛衣", "山岭"),
]
FORMS = [
    ["Verse", "Chorus", "Verse", "Chorus", "Bridge", "Chorus", "Outro"],
    ["Verse", "Verse", "Chorus", "Verse", "Chorus", "Bridge", "Chorus"],
    ["Chorus", "Verse", "Pre-Chorus", "Chorus", "Verse", "Bridge", "Chorus"],
    ["Verse", "Pre-Chorus", "Chorus", "Verse", "Pre-Chorus", "Chorus", "Outro"],
]


def request(i):
    rng = random.Random(SEED + i)
    zh = bool(i % 2)
    scene = (i // 2) % len(SCENES)
    form = (i // (2 * len(SCENES))) % len(FORMS)
    template = f"{int(zh)}-{scene}-{form}"
    a, b, c, d, A, Bb, C, D = SCENES[scene]
    tag = [
        "Mandarin" if zh else "English",
        rng.choice(GENRES),
        rng.choice(MOODS),
        rng.choice(["male vocal", "female vocal", "mixed duet", "female vocals", "male vocals"]),
        *rng.sample(TIMBRES, 2),
    ]
    bpm = 68 + (i * 37) % 83
    meter = ["4/4", "3/4", "6/8", "4/4", "4/4"][i % 5]
    n = 4 + (i * 17) % 41
    intro = (
        [
            f"By the {b} in the fading light",
            f"I keep a {c} in my hand",
            f"Across the {d} I hear you call",
            f"Come back to the {a}",
        ]
        if not zh
        else [f"我在{Bb}等天亮", f"手里的{C}还留着你的温度", f"隔着{D}听见你的声音", f"回到那{A}"]
    )
    hooks = [
        ["Come home", "Stay close", "Slow down", "Hold on"],
        ["Tell me why", "Take me there", "Sing it out", "Say my name"],
        ["We are free", "We are young", "We can fly", "We belong"],
        ["One more night", "One more day", "One more chance", "One more time"],
    ]
    zh_hooks = [
        ["回来吧", "别走远", "慢一点", "等一等"],
        ["告诉我", "带我走", "唱出来", "喊我的名字"],
        ["我们自由", "我们年轻", "我们能飞", "我们在一起"],
        ["再一夜", "再一天", "再一次", "再一回"],
    ]
    hook = rng.choice((zh_hooks if zh else hooks)[form]) + ("，" + A if zh else ", my " + a)
    if zh:
        pool = [
            x + y
            for x in ["你说", "我想", "也许", "记得", "谁还相信", "梦里", "曾经", "明天"]
            for y in [
                f"{D}会带我回家",
                f"{C}藏着秘密",
                f"{Bb}开满了花",
                "时光可以停下",
                "脚步会有回音",
                "沉默也是回答",
                "重逢无需约定",
                "夜会慢慢变浅",
                "风会记住我们的名字",
            ]
        ]
    else:
        pool = [
            x + " " + y
            for x in [
                "I know",
                "You said",
                "I dreamed",
                "They say",
                "Maybe",
                "I remember",
                "Do you think",
                "I wish",
            ]
            for y in [
                f"the {d} could sing",
                f"this {c} could speak",
                f"the {b} would glow",
                "our shadows could dance",
                "the night would last",
                "the road would bend",
                "we could begin again",
                "the wind would carry us",
                "the light would lead us home",
            ]
        ]
    rng.shuffle(pool)
    rng.shuffle(intro)
    lengths = [4] * (n // 4)
    if n % 4:
        lengths[-1] += n % 4
    lyrics = []
    for j, k in enumerate(lengths):
        section = FORMS[form][j % 7]
        lines = [pool.pop() for _ in range(k)]
        if j == 0:
            lines[:2] = intro[:2]
        if section == "Chorus" or j == len(lengths) - 1:
            lines[-1] = hook
        if j == 1:
            lines[0] = intro[2]
        lyrics.append("[" + section + "]\n" + "\n".join(lines))
    return dict(
        id=f"plan_{i:05}",
        source="hindsight",
        template=template,
        seed=SEED + i,
        rich_tags=tag,
        requested_bpm=bpm,
        requested_meter=meter,
        style=", ".join(tag + [f"{bpm} BPM", meter]),
        lyrics="\n\n".join(lyrics),
        n_lines=n,
    )


def generate(i, pipe):
    q = request(i)
    path = RAW / (q["id"] + ".json")
    if path.exists():
        return json.loads(path.read_text())
    plan = pipe.plan(style=q["style"], lyrics=q["lyrics"], seed=q["seed"], id=q["id"])
    if plan.timing["backend_actual"] != "vllm":
        raise RuntimeError("unexpected fallback")
    row = dict(
        **q,
        abc=plan.abc,
        truncated=plan.truncated,
        wall=plan.timing["seconds"],
        tokens=plan.timing["output_tokens"],
    )
    save(path, row)
    return row


def engine():
    from yue2 import YuE2Pipeline
    from yue2.fast import preload_vllm

    pipe = YuE2Pipeline.from_pretrained(
        backend="vllm",
        device="cuda",
        local_files_only=True,
        progress=False,
        verify_hashes=False,
        vllm_max_num_seqs=20,
        vllm_gpu_memory_utilization=0.76,
    )
    preload_vllm(pipe)
    return pipe


def run(pilot=False):
    RAW.mkdir(exist_ok=True)
    B.mkdir(exist_ok=True)
    started = time.time()
    pipe = engine()
    print("vLLM ready", time.time() - started, flush=True)
    t = time.time()
    from align_lrc_abc import hindsight

    target = 20 if pilot else 1500
    idx = valid = 0
    try:
        with ThreadPoolExecutor(20) as pool:
            pending = set()
            while valid < target:
                while len(pending) < min(20, target - valid):
                    name = f"plan_{idx:05}.json"
                    if not pilot and (B / name).exists():
                        valid += int(json.loads((B / name).read_text())["valid"])
                    else:
                        pending.add(pool.submit(generate, idx, pipe))
                    idx += 1
                if not pending:
                    break
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for task in finished:
                    row = task.result()
                    print(row["id"], row["tokens"], row["truncated"], flush=True)
                    if pilot:
                        valid += 1
                    else:
                        item = hindsight(row)
                        save(B / (row["id"] + ".json"), item)
                        valid += int(item["valid"])
                if idx >= 60 and valid == 0:
                    raise RuntimeError("no valid plans")
            if pilot:
                save(
                    ROOT / "pilot" / "hindsight_time.json",
                    dict(start=t, end=time.time(), n=idx, load_s=t - started),
                )
    finally:
        pipe.close()


if __name__ == "__main__":
    run("--pilot" in sys.argv)
