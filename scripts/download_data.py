"""Download the exact Kaggle versions used by this project and verify their checksums.

Credentials, first match wins:
  1. KAGGLE_API_TOKEN environment variable (a Kaggle API token)
  2. ~/.kaggle/access_token (the same token saved to a file)
  3. ~/.kaggle/kaggle.json (legacy username and key)

Usage: python scripts/download_data.py [--force] [--dest DIR]
"""

import argparse
import base64
import hashlib
import io
import json
import os
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from football_without_xg.config import DATA_RAW, DATASETS  # noqa: E402

API = "https://www.kaggle.com/api/v1/datasets/download/{slug}?datasetVersionNumber={version}"


def auth_header():
    token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    token_file = Path.home() / ".kaggle" / "access_token"
    legacy = Path.home() / ".kaggle" / "kaggle.json"
    if not token and token_file.exists():
        token = token_file.read_text().strip()
    if token:
        return f"Bearer {token}"
    if legacy.exists():
        creds = json.loads(legacy.read_text())
        pair = f"{creds['username']}:{creds['key']}".encode()
        return "Basic " + base64.b64encode(pair).decode()
    sys.exit(
        "No Kaggle credentials found. Create an API token at kaggle.com/settings and either set "
        "KAGGLE_API_TOKEN or save the token in ~/.kaggle/access_token."
    )


def md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def fetch(slug, version, header):
    request = urllib.request.Request(API.format(slug=slug, version=version), headers={"Authorization": header})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read()
    except urllib.error.HTTPError as err:
        sys.exit(f"Kaggle returned HTTP {err.code} for {slug} version {version}. Check your token.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="download even if a valid file exists")
    parser.add_argument("--dest", type=Path, default=DATA_RAW, help="output folder")
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)

    header = None
    archives = {}
    for name, (slug, version, member, expected) in DATASETS.items():
        target = args.dest / f"{name}.csv"
        if target.exists() and not args.force and md5(target.read_bytes()) == expected:
            print(f"{name}: present, checksum ok")
            continue
        header = header or auth_header()
        if (slug, version) not in archives:
            print(f"{name}: downloading {slug} version {version}")
            archives[(slug, version)] = fetch(slug, version, header)
        data = zipfile.ZipFile(io.BytesIO(archives[(slug, version)])).read(member)
        if md5(data) != expected:
            sys.exit(f"{name}: checksum mismatch, got {md5(data)}, expected {expected}. Not saved.")
        target.write_bytes(data)
        print(f"{name}: saved {target}, checksum ok")


if __name__ == "__main__":
    main()
