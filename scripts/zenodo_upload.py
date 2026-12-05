"""Upload the model-release package to Zenodo as an unpublished DRAFT.

    export ZENODO_TOKEN=...          # Zenodo → Applications → Personal access token
                                     # scopes: deposit:write, deposit:actions
    python -m scripts.build_model_release            # builds and checks release/zenodo/
    python -m scripts.zenodo_upload --sandbox        # dry run on sandbox.zenodo.org
    python -m scripts.zenodo_upload                  # real Zenodo, creates a draft
    python -m scripts.zenodo_upload                  # rerun = resume the draft, upload missing files

The script never publishes. Review the draft in the browser (files, metadata,
reserved DOI) and press "Publish" there; a published record cannot be deleted,
only superseded by a new version.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RETRIES = 4
HOSTS = {False: "https://zenodo.org", True: "https://sandbox.zenodo.org"}


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


class Progress:
    """File wrapper that prints upload progress while requests streams it."""

    def __init__(self, fh, size):
        self.fh, self.size, self.done, self.t0 = fh, size, 0, time.time()

    def __len__(self):
        # lets requests send a plain Content-Length body instead of chunked encoding
        return self.size

    def __iter__(self):
        while chunk := self.fh.read(1 << 20):
            self.done += len(chunk)
            rate = self.done / max(time.time() - self.t0, 1e-6)
            eta = (self.size - self.done) / max(rate, 1)
            print(f"\r    {100 * self.done / self.size:5.1f} %  {rate / 1e6:5.2f} MB/s  "
                  f"ETA {eta / 60:5.1f} min", end="", flush=True)
            yield chunk


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sandbox", action="store_true", help="use sandbox.zenodo.org")
    p.add_argument("--dir", default=str(ROOT / "release/zenodo"))
    p.add_argument("--metadata", default=str(ROOT / "docs/zenodo/metadata.json"))
    p.add_argument("--deposition", type=int, help="existing draft id (resume)")
    p.add_argument("--new", action="store_true",
                   help="always create a new draft (default: resume a draft with the same title)")
    a = p.parse_args()

    token = os.environ.get("ZENODO_TOKEN")
    if not token:
        sys.exit("ZENODO_TOKEN is not set")
    meta = json.loads(Path(a.metadata).read_text())
    if "TODO" in json.dumps(meta["metadata"]["creators"]):
        sys.exit(f"fill in the creators in {a.metadata} first")
    for c in meta["metadata"]["creators"]:
        for k in ("affiliation", "orcid"):   # Zenodo rejects empty strings
            if not c.get(k):
                c.pop(k, None)

    out = Path(a.dir)
    files = sorted(f for f in out.iterdir() if f.is_file())
    if not (out / "SHA256SUMS").exists() or len(files) < 4:
        sys.exit(f"{out} is incomplete; run python -m scripts.build_model_release")

    api = HOSTS[a.sandbox] + "/api"
    s = requests.Session()
    s.headers["Authorization"] = f"Bearer {token}"

    dep_id = a.deposition
    if not dep_id and not a.new:
        # resume an unfinished draft with the same title instead of creating a second one
        r = s.get(f"{api}/deposit/depositions", params={"status": "draft", "size": 100})
        r.raise_for_status()
        same = [d for d in r.json() if not d.get("submitted")
                and d.get("title") == meta["metadata"]["title"]]
        if len(same) > 1:
            sys.exit("several drafts with this title: " + ", ".join(str(d["id"]) for d in same)
                     + "; choose one with --deposition <id>")
        if same:
            dep_id = same[0]["id"]
            print(f"Resuming existing draft {dep_id}")
    if dep_id:
        r = s.get(f"{api}/deposit/depositions/{dep_id}")
    else:
        r = s.post(f"{api}/deposit/depositions", json={})
    r.raise_for_status()
    dep = r.json()
    if dep.get("submitted"):
        sys.exit("deposition is already published; create a new version instead")
    r = s.put(f"{api}/deposit/depositions/{dep['id']}", json=meta)
    if not r.ok:
        sys.exit(f"metadata rejected: {r.status_code} {r.text}")
    dep = r.json()
    bucket = dep["links"]["bucket"]
    remote = {f["filename"]: f["checksum"] for f in dep.get("files", [])}
    print(f"Draft id {dep['id']}: {dep['links']['html']}")
    print(f"(resume after an interruption with --deposition {dep['id']})", flush=True)

    for f in files:
        local = md5(f)
        if remote.get(f.name) == local:
            print(f"  skip   {f.name} (already uploaded)")
            continue
        print(f"  upload {f.name} ({f.stat().st_size / 1e6:.0f} MB)", flush=True)
        for attempt in range(1, RETRIES + 1):
            try:
                with open(f, "rb") as fh:
                    r = s.put(f"{bucket}/{f.name}", data=Progress(fh, f.stat().st_size),
                              timeout=(30, 7200))
                print()
                if r.status_code < 500:
                    break
                err = f"{r.status_code} {r.reason}"
            except (requests.ConnectionError, requests.Timeout) as e:
                print()
                err = f"{type(e).__name__}: {e}"
            if attempt == RETRIES:
                sys.exit(f"{f.name}: giving up after {RETRIES} attempts ({err}); "
                         f"rerun the script to resume")
            wait = 60 * attempt
            print(f"    {err}; retry {attempt + 1}/{RETRIES} in {wait} s", flush=True)
            time.sleep(wait)
        r.raise_for_status()
        got = r.json().get("checksum", "").removeprefix("md5:")
        if got != local:
            sys.exit(f"checksum mismatch for {f.name}: {got} != {local}")

    # final check: every local file is in the draft with the right checksum
    r = s.get(f"{api}/deposit/depositions/{dep['id']}")
    r.raise_for_status()
    remote = {x["filename"]: x["checksum"] for x in r.json().get("files", [])}
    missing = [f.name for f in files if remote.get(f.name) != md5(f)]
    extra = sorted(set(remote) - {f.name for f in files})
    if missing or extra:
        sys.exit(f"draft incomplete — missing/wrong: {missing}, unexpected: {extra}")
    print(f"\nAll {len(files)} files in the draft, checksums ok.")

    doi = dep["metadata"].get("prereserve_doi", {}).get("doi", "?")
    print(f"\nDraft (NOT published): {dep['links']['html']}")
    print(f"Reserved DOI: {doi}")
    print("Check files and metadata in the browser, then publish there.")


if __name__ == "__main__":
    main()
