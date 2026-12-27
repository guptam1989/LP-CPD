"""Download the two small public benchmarks used in Stage 9 (data files only; nothing is executed).

TEP  : Tennessee Eastman Process, Braatz et al. (Chiang, Russell & Braatz 2001), mirror
       github.com/camaramm/tennessee-eastman-profBraatz  (d00.dat normal training, dXX_te.dat test, fault at sample 160)
SKAB : Skoltech Anomaly Benchmark, github.com/waico/SKAB (GPL-3.0), data/ folder only

usage: python fetch_data.py
"""
import os, requests

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datasets")
UA = {"User-Agent": "research-client"}


def get(url, dst):
    if os.path.exists(dst):
        return
    r = requests.get(url, timeout=60, headers=UA)
    r.raise_for_status()
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "wb") as f:
        f.write(r.content)


def tep():
    base = "https://raw.githubusercontent.com/camaramm/tennessee-eastman-profBraatz/master/"
    names = ["LICENSE", "README.md", "readme.txt"] + [f"d{i:02d}{s}.dat" for i in range(22) for s in ("", "_te")]
    for n in names:
        get(base + n, os.path.join(ROOT, "tep", n))
    print("TEP:", len(names), "files")


def skab():
    api = "https://api.github.com/repos/waico/SKAB/contents/"

    def walk(path):
        for e in requests.get(api + path, timeout=60, headers=UA).json():
            if e["type"] == "dir":
                walk(e["path"])
            elif e["name"].endswith((".csv", ".md")):
                get(e["download_url"], os.path.join(ROOT, "skab", e["path"]))
    walk("data")
    get("https://raw.githubusercontent.com/waico/SKAB/master/LICENSE", os.path.join(ROOT, "skab", "LICENSE"))
    n = sum(len(f) for _, _, f in os.walk(os.path.join(ROOT, "skab")))
    print("SKAB:", n, "files")


if __name__ == "__main__":
    tep()
    skab()
