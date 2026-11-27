"""Download the public UCI datasets into data/raw/ (Windows, Linux and macOS).

Usage:  python scripts/download_data.py [--skip-large]
--skip-large skips US Census Data (1990), about 360 MB unpacked, which only the running-time experiment needs.
"""
import argparse
import os
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
SOURCES = {
    "bank": "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip",
    "adult": "https://archive.ics.uci.edu/static/public/2/adult.zip",
    "credit": "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip",
    "diabetes": "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip",
    "census1990": "https://archive.ics.uci.edu/static/public/116/us+census+data+1990.zip",
}


def unzip_all(path, dest):
    with zipfile.ZipFile(path) as z:
        z.extractall(dest)
    for dirpath, _, files in os.walk(dest):          # nested archives (e.g. bank.zip)
        for f in files:
            if f.endswith(".zip"):
                inner = os.path.join(dirpath, f)
                with zipfile.ZipFile(inner) as z:
                    z.extractall(dirpath)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-large", action="store_true")
    args = ap.parse_args()
    os.makedirs(RAW, exist_ok=True)
    for name, url in SOURCES.items():
        if args.skip_large and name == "census1990":
            continue
        zpath = os.path.join(RAW, f"{name}.zip")
        if not os.path.exists(zpath):
            print("downloading", url)
            urllib.request.urlretrieve(url, zpath)
        unzip_all(zpath, os.path.join(RAW, name))
        print("ok", name)
    print("next: python scripts/prepare_data.py")


if __name__ == "__main__":
    main()
