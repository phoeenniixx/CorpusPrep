"""Fetch ABCD and the Taskmaster-2 flights file into data/raw/. Skips a file that is already there."""

import os
import urllib.request

FILES = {
    "data/raw/abcd_v1.1.json.gz": "https://github.com/asappresearch/abcd/raw/master/data/abcd_v1.1.json.gz",
    "data/raw/tm2_flights.json": (
        "https://github.com/google-research-datasets/Taskmaster/raw/master/TM-2-2020/data/flights.json"
    ),
}

if __name__ == "__main__":
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    for path, url in FILES.items():
        target = os.path.join(root, path)
        if os.path.exists(target):
            print(f"have {path}")
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        # to a temporary name first, so a download that stops halfway is not taken for the file
        urllib.request.urlretrieve(url, target + ".part")
        os.replace(target + ".part", target)
        print(f"fetched {path}, {os.path.getsize(target) / 1e6:.1f} MB")
