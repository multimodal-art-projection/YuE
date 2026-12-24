"""Freeze the held-out panel before even the native smoke requests are built."""
import json
import random
import re
import unicodedata

from r2_common import BUCKETS, PROMPTS, ROOT, SEED, save

QQ = ROOT / "data_prep/dataset_qq_v1"
BANDS = [(5, 12), (9, 18), (14, 26), (20, 36), (28, 48), (36, 60)]
LANG = ("Mandarin", "English")
PAIRS = [(90, 135, 18), (120, 180, 24), (150, 210, 28)]


def key(lyrics):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC",
                  re.sub(r"(?m)^\[[^]]+\]\s*$", "", lyrics)).casefold())


def count(text):
    return sum(bool(s.strip()) and not s.strip().startswith("[") for s in text.splitlines())


def qq(split):
    # Whitelist only the source identity, artist set, requested tags and lyric payload.
    with (QQ / (split + ".jsonl")).open() as src:
        for line in src:
            r = json.loads(line)
            lyrics = r["prompt"].split("\n[Lyrics]\n", 1)[1].rstrip("\n")
            yield dict(source_id=str(r["id"]), group="qq_heldout" if split == "test" else "qq",
                       artists=list(map(str, r["singer_ids"])), style=r["tags"],
                       language=r["tags"].split(",")[0], lyrics=lyrics, n_lines=count(lyrics))


# Original bilingual lyrics. Each tuple supplies a setting, a recurring refrain
# and a second scene. No overlap with the train-time scene or lyric templates.
STORIES = [
 ("bright garage soul, handclaps and muted brass, close female vocal, dry stop-time ending, 116 BPM, 4/4",
  "旧鞋底沾了蓝油漆|楼梯间响起口哨声|转过街角的小店|你还在和老板讲价",
  "鞋带松了就停一下|慢一点也能到家|从今天走到明天|让鞋印开出蓝色的花",
  "The paint is wet under my shoe|A whistle fills the stairwell|You sell a joke for half a smile|The grocer rings his brass bell",
  "Tie my laces one more time|Take the long way home with me|A garden grows behind our feet|As blue as any sea"),
 ("low male vocal, dusky acoustic bolero, nylon strings and hand drum, a lift into the refrain, 92 BPM, 4/4",
  "电影院换了招牌|银幕折成两半|散场的人撑起了伞|雨水滑过我的袖口",
  "借我一张空白的票|我想重看那一分钟|你笑着把灯关掉|银幕上亮起了星空",
  "The picture house has lost its name|The screen is folded down|The audience puts up its sails|The rain has come to town",
  "Give me a ticket with nothing on it|Play that minute one more time|Your little laugh as the room goes dark|A whole sky for a dime"),
 ("airy female alto, chamber folk waltz, pizzicato cello, soft accordion, swelling final harmony, 99 BPM, 3/4",
  "外婆给我的玻璃瓶|装满晒干的橘子皮|拧开盖子闻一闻|就看见她小小的厨房",
  "橘子香啊橘子香|顺着指尖过海洋|再远也闻得到|小时候的那束阳光",
  "Grandma left a jar of peel|Dry and curled like little ears|I twist the lid a quarter turn|And step across the years",
  "Bitter orange on my fingers|Little suns in rows of three|Every time the kitchen opens|You are standing next to me"),
 ("male and female call and response, agile jazz funk, clavinet and syncopated bass, live room drums, 112 BPM, 4/4",
  "我们的电台只播一天|天线伸到云里面|你念出陌生的名字|我把杂音调小一点",
  "有人听见吗|把窗台的小灯打开|一盏接着一盏|点亮了城市的海",
  "Our radio runs for just one day|The aerial tickles the sky|You read the strangers' names out loud|I turn the static down a little",
  "Can you hear us out there now|Put a light up on your sill|One by one the city answers|All the way up to the hill"),
 ("warm contralto, slow burning country soul, tremolo guitar and organ, restrained brushes, rising gospel harmonies, 81 BPM, 4/4",
  "爸爸留下的修理铺|还贴着褪色的价目表|我学着听齿轮的声音|在手心里转动一颗螺丝",
  "把旧日子修好|把钟拨回九点半|那时你刚收工|还肯陪我吃一碗面",
  "The price list in my father's shop|Has faded to a shade of gold|I listen to a wheel turn round|And feel a little less alone",
  "Put the pieces back together|Set the clock to half past nine|When your hands were done with working|And you had a little time"),
 ("intimate tenor, expansive post-rock ballad, ebow guitar over felt piano, toms build gradually to a choral coda, 78 BPM, 4/4",
  "盐田像散落的镜子|白鹭站在水中央|你脱下旧草帽|用它接住一滴汗",
  "等海水结成了盐|等汗水落回海面|我会沿着白色的路|回到你身边",
  "The salt pans lie in broken squares|A heron stands in one alone|You tip the brim of your old hat|And call the early workers home",
  "When the water turns to salt|When the salt returns to sea|I will take the long white road|Back to where you waited for me"),
 ("smoky female lead, late-night samba, nylon guitar with shaker, gentle woodwind countermelody, 106 BPM, 4/4",
  "裁缝店的灯还亮着|针脚像一行小字|我把裙摆放长一点|明天要去跳舞了",
  "量一量我的快乐|还剩下几寸呢|裁一片夜色给我|做一件会飞的衣裳",
  "The tailor keeps a single bulb|A silver needle writes in thread|I ask her for a longer hem|Tomorrow we will dance again",
  "Take the measure of my joy|See how many inches more|Cut a little cloth from night|Send me flying through the door"),
 ("gravelly male vocal, North African desert blues, rolling hand percussion and electric guitar, wide open chorus, 102 BPM, 4/4",
  "我们修了一座桥|让山羊过了溪|最小那只不敢走|靠在哥哥的脚边",
  "一步再一步|石头也会唱起歌|等到铃声响成一片|你就到了河那边",
  "We built a bridge of broken stone|To walk the goats across the creek|The smallest one was trembling|Against my brother's knee",
  "One more step and then another|Hear the stones begin to sing|You will be across the water|When the little brass bells ring"),
 ("whispered alto, nocturnal electronic pop, pulsing analog bass and glass marimba, layered vocal echoes, 94 BPM, 4/4",
  "天文馆的门关了|管理员在扫地|最后一颗人造的星|还停在我的手心",
  "借我一点光|照一照回家的路|夜色再深一点|才看得清你的眼睛",
  "The planetarium is closed|The keeper sweeps the floor|A little manufactured star|Is caught inside my palm",
  "Lend a little light to me|Show the way along the lane|Only when the dark comes down|Can I see your eyes again")
]

# Additional verses in narrative order, indexed by story.
EXTRA = [
 [], [("我绕到后门等你|听见放映机停了|你从口袋里摸出|两颗融化的糖",
       "I wait beside the exit sign|The old projector slows|You find two sweets inside your coat|As soft as melting snow")],
 [("她说苦味别丢掉|留一点才有滋味|我踮起脚尖尝一口|酸得闭上了眼睛",
   "She said to leave the bitter part|It keeps the sweetness true|I stood on tiptoe for a taste|And squeezed my eyes in two"),
  ("如今我也有了孩子|她缠着我要糖吃|我把瓶子递给她|听她轻轻叫了一声",
   "My daughter pulls my sleeve today|And asks me for a little sweet|I pass the jar across the table|She lifts herself up on her feet")],
 [("有人点了一首舞曲|有人想听天气预报|楼下的小孩拿着话筒|大声说他长高了",
   "Somebody asks us for a dance|Somebody wants a chance of snow|The boy downstairs takes the microphone|To tell the world how tall he's grown"),
  ("你把声音放得很轻|替人念一封道歉信|电话那头没有说话|只传来一声叹息",
   "You read a letter very softly|An apology from long ago|The other end is very quiet|Someone lets a long breath go"),
  ("快到午夜了|我们还剩三分钟|把心事说完吧|明天就要搬走了",
   "Three more minutes till the hour|Three more minutes left to say|All the things we never told you|Tomorrow we will move away")],
 [("隔壁送来一只闹钟|坏了十年还舍不得扔|老人说那是结婚礼物|要我别换掉铃声",
   "A neighbour brings a little clock|That hasn't rung in many years|A wedding gift he can't let go|The bell is all he wants to hear"),
  ("我找到抽屉里的图纸|背面画着一个小孩|歪歪扭扭的两只手|捧着一颗大大的心",
   "A drawing in the bottom drawer|A child upon the other side|Two crooked hands around a heart|Nearly half a page wide"),
  ("我把发条慢慢上紧|仔细擦掉边上的灰|突然清脆的一声|把午睡的猫吵醒",
   "I wind the spring a little tighter|Brush the dirt out of the seam|A sudden ringing fills the room|And wakes the kitten from a dream"),
  ("关上门前留一盏灯|给晚归的人指路|你的围裙挂在墙上|风一吹就动了",
   "I leave a light above the door|For anyone still walking late|Your apron on the yellow wall|Moves when I shut the gate")],
 [("清晨把木耙扛在肩上|赤脚踩过细细的沙|你教我辨认风向|听竹竿轻轻地响",
   "We lift the rakes before the dawn|And feel the sand between our toes|You teach me how to read the wind|By listening to bamboo poles"),
  ("那年我要去远方|你把盐包在纸里|放进最小的口袋|说是家里的味道",
   "The year I left to find a job|You folded salt in paper twice|And put it in my smallest pocket|A taste of home to put on rice"),
  ("北方的冬天很长|雪落在空旷的广场|我在白茫茫的路上|想起那片盐田",
   "The northern winter lasted long|The market square was deep in snow|I looked across the whiteness there|And saw the fields I used to know"),
  ("我寄给你一双新鞋|你却一直没穿|说要等我回来|一起去赶集",
   "I sent a pair of shoes to you|You kept them in their paper still|You said the day that I returned|We'd walk together up the hill"),
  ("车停在熟悉的路口|一双新鞋踩着沙|你远远地向我招手|像白鹭张开了翅膀",
   "The engine stops beside the bend|New shoes upon the silver sand|You wave your arms above your head|A heron coming in to land")],
 [("她把软尺绕了两圈|问我还怕不怕|我说害怕也要去|这次不想再等了",
   "She winds the ribbon round me twice|And asks me if I'm frightened still|I tell her I have waited long|And I will go against my will"),
  ("第一次走进舞厅|脚步还有一点乱|有人伸出一只手|刚好接住了我",
   "The first time on the wooden floor|My feet forget the way to move|A hand appears in front of me|And sets me gently in the groove")],
 [("哥哥摘下一朵花|放在石头中间|它低着头闻了闻|终于向前走了",
   "My brother picked a little flower|And laid it on the nearest stone|She dipped her nose to catch the scent|And took a step all on her own"),
  ("山谷里下起了雨|溪水变得很急|我们牵着彼此的手|慢慢走到对岸",
   "The rain came spilling down the ridge|The water gathered at our feet|We took each other by the hand|And made our way across the creek"),
  ("如今轮到我害怕|哥哥已去了远方|我想起那朵小花|就在脚下开放",
   "And now it is my turn to fear|My brother's on a distant shore|I see a flower at my feet|Just like the one he picked before")],
 [("我沿着旋转的楼梯|走到空荡荡的街上|一辆车慢慢开过|车窗里有你的脸",
   "I follow down the winding stairs|And step into the empty street|A passing car goes slowly by|Your face is in the window seat"),
  ("你说今晚没有云|可以看见真正的星|我们一路走到山顶|把城市留在身后",
   "You say the sky is clear tonight|We ought to see the real thing|We climb the hill above the houses|And leave behind the city's ring"),
  ("不用讲那些传说|也不必问星座|让我们坐一会儿|等眼睛习惯黑夜",
   "No need to tell the ancient tales|No need to name the shapes we find|Let's sit together for a while|And let the darkness change our eyes")]
]


def rich(i, lang, n):
    idx = int(lang == "English")
    tags, *body = STORIES[i]
    verse, hook = body[2*idx:2*idx+2]
    verses = [verse] + [v[idx] for v in EXTRA[i]]
    sections = []
    left = n
    while left:
        refrain = left <= 4 or (len(sections) % 3 == 1 and left >= 8) or not verses
        lines = (hook if refrain else verses.pop(0)).split("|")[:min(4, left)]
        sections.append(("[Chorus]" if refrain else "[Verse]") + "\n" + "\n".join(lines))
        left -= len(lines)
    return dict(group="rich_ood", source_id=f"story-{i}-{lang}", language=lang,
                artists=[], style=f"{lang}, {tags}", lyrics="\n\n".join(sections), n_lines=n)


def build():
    rng = random.Random(SEED)
    banned = {a for split in ("train", "val") for r in qq(split) for a in r["artists"]}
    choices = [r for r in qq("test") if r["artists"] and not banned.intersection(r["artists"])]
    rng.shuffle(choices)
    used, texts, rows = set(), set(), []

    def closest(lang, band, ideal):
        lo, hi = band
        candidates = [p for p in choices if p["language"] == lang and lo <= p["n_lines"] <= hi
                      and not used.intersection(p["artists"]) and key(p["lyrics"]) not in texts]
        p = min(candidates, key=lambda p: abs(p["n_lines"] - ideal))
        used.update(p["artists"])
        texts.add(key(p["lyrics"]))
        return p

    def add(p, target, render=False, pair=None):
        assert p["n_lines"] == count(p["lyrics"])
        rows.append(dict(**p, id=f"{p['source_id']}-{target}", target_s=target, seed=SEED,
                         is_pair=pair is not None, pair_id=pair, render_audio=render))

    for i, (target, band, n) in enumerate(zip(BUCKETS, BANDS, [8, 12, 16, 24, 32, 40])):
        for j, lang in enumerate(LANG):
            add(closest(lang, band, sum(band)/2), target, i % 2 == j)
            add(rich(i, lang, n), target, i % 2 != j)
    for i, (short, long, n) in enumerate(PAIRS):
        for p in (closest(LANG[(i+1)%2], (16, 28), n),
                  rich(i+6, LANG[i%2], n)):
            for t in (short, long):
                add(p, t, pair=p["source_id"])
    assert len({key(p["lyrics"]) for p in rows}) == 30
    save(PROMPTS, rows)
    print([(p["id"], p["n_lines"]) for p in rows])


if __name__ == "__main__":
    build()
