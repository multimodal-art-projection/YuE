"""Run on intern. Supply expiring GET credentials via encrypted stdin into private tmpfs."""

import concurrent.futures
import subprocess
import sys


def issue(part):
    name = f"qq_singing_80k_part_{part}_of_080.tar.zst"
    obj = "s3://noiz-storage/data/pengjun/vae/music_batch2/" + name
    link = subprocess.check_output(
        ["aws", "s3", "presign", obj, "--expires-in", "21600"], stderr=subprocess.DEVNULL
    ).strip()
    if not link.startswith(b"https://"):
        raise RuntimeError("GET signing failed")
    return part.encode() + b" " + link + b"\n"


if __name__ == "__main__":
    parts = sys.argv[1].split(",")
    assert all(x.isdigit() and len(x) == 3 and 1 <= int(x) <= 24 for x in parts)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        buf = b"".join(pool.map(issue, parts))
    cmd = """set -e; umask 077; cd /dev/shm/yue2-67701528-urls
    while read -r part link; do
      if ! test -f "/workspace/yue2-exp/data_prep/parts/$part.json"; then
        printf '%s' "$link" > "$part.next"; mv "$part.next" "$part"
      fi
    done"""
    subprocess.run(sys.argv[2:] + [cmd], input=buf, check=True)
