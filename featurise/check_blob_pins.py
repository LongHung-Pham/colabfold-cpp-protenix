#!/usr/bin/env python3
"""Hold fetch.h's af3-any-model table to Hugging Face: every file the same bytes at the one revision as at its `since`.

    python3 featurise/check_blob_pins.py <featurise binary>             # every file and companion
    python3 featurise/check_blob_pins.py <featurise binary> --since=<name>   # which commit a file's current bytes date from

The fetcher (fetch.h) downloads every file from AF3_ANY_MODEL_REVISION and records the file's `since` commit as its
identity in the cache, so a re-pin that leaves a file's bytes alone re-downloads nothing. That is only true while each
file's bytes at the revision ARE its bytes at `since` - which is what this asks, file by file, from each file's LFS
hash (Hugging Face's paths-info API, no download). A file whose bytes changed needs its `since` moved to the commit
that changed it (--since=<name> finds it), and then it is fetched afresh. Standard library only; reads the table from
`featurise dump-tables`, so nothing here parses C++.
"""
import json
import subprocess
import sys
import urllib.request

API = "https://huggingface.co/api/models/sokrypton/af3-any-model"


def get(url, body=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def oid(rev, path):
    found = get(f"{API}/paths-info/{rev}", {"paths": [path]})
    if not found:
        return None
    return (found[0].get("lfs") or {}).get("oid") or found[0].get("oid")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    blobs = json.loads(subprocess.run([sys.argv[1], "dump-tables"], check=True, capture_output=True, text=True).stdout)["blobs"]
    revision, files = blobs["revision"], blobs["files"]
    since = next((a.split("=", 1)[1] for a in sys.argv[2:] if a.startswith("--since=")), None)
    if since is not None:
        entry = next((f for f in files if f["name"] == since), None)
        if entry is None:
            sys.exit(f"no file named {since}")
        target, found = oid(revision, entry["file"]), None
        for c in get(f"{API}/commits/{revision}?limit=1000"):   # newest first
            if oid(c["id"], entry["file"]) != target:
                break
            found = c
        print(f"{since}: {entry['file']} has had its bytes since {found['id']} ({found['title'][:70]})")
        return
    failures, checked = [], 0
    for f in files:
        for path in [f["file"]] + ([f["companion"]] if f["companion"] else []):
            at, then = oid(revision, path), oid(f["since"], path)
            checked += 1
            if at is None:
                failures.append(f"{f['name']}: {path} is not in af3-any-model at {revision[:8]}")
            elif at != then:
                failures.append(f"{f['name']}: {path} changed between {f['since'][:8]} and {revision[:8]} - move its since "
                                f"(--since={f['name']}), and it is fetched afresh")
    for line in failures:
        print("FAIL", line)
    if failures:
        sys.exit(f"{len(failures)} of {checked} af3-any-model files are not what the table says")
    print(f"{checked} af3-any-model files ({len(files)} entries): the same bytes at {revision[:8]} as at their since")


if __name__ == "__main__":
    main()
