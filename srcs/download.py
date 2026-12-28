"""Explicit downloads of the preprocessed CSI files attached to the code release."""

import hashlib
import json
import os
import sys
from http.client import HTTPException
from importlib.resources import files
from urllib.request import Request, urlopen

BLOCK = 2**20
DATA_LICENSE_URL = "https://github.com/xybarnett/TransAlpha/blob/v0.8.1/DATA_LICENSE.md"
MANIFESTS = {"csi300": "csi300.json", "csi500": "csi500.json"}


def verify(path, record):
    """Always check an existing file. Leave user-supplied inputs untouched."""
    if not path.is_file() or path.stat().st_size != record["size"]:
        raise ValueError(f"Missing file or incorrect size for {path}")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(BLOCK), b""):
            digest.update(block)
    if digest.hexdigest() != record["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}. Keep it and choose another --data root.")


def fetch_part(output, url, part):
    """Resume at a byte offset within one release asset, checking its complete digest."""
    start = output.tell()
    size = part["size"]
    digest = hashlib.sha256()
    have = 0
    while have < size:
        block = output.read(min(BLOCK, size - have))
        if not block:
            break
        have += len(block)
        digest.update(block)

    if have < size:
        print(f"Fetching {part['name']} from byte {have:,} of {size:,}", flush=True)
        headers = {"Range": f"bytes={have}-"} if have else {}
        request = Request(f"{url}/{part['name']}", headers=headers)
        with urlopen(request, timeout=90) as response:
            if response.status == 206:
                expected = f"bytes {have}-{size - 1}/{size}"
                if response.headers.get("Content-Range") != expected:
                    raise ValueError(f"Unexpected byte range for {part['name']}")
            elif response.status == 200:
                # Some servers ignore Range. Restart only this asset.
                output.seek(start)
                digest = hashlib.sha256()
                have = 0
            else:
                raise ValueError(f"Unexpected HTTP status {response.status}")
            while have < size:
                block = response.read(min(BLOCK, size - have))
                if not block:
                    raise OSError(f"Incomplete download of {part['name']}")
                output.write(block)
                digest.update(block)
                have += len(block)
                if sys.stdout.isatty() and (have % (64 * BLOCK) < BLOCK or have == size):
                    print(
                        f"\r{part['name']} {have / size:6.1%}",
                        end="\n" if have == size else "",
                        flush=True,
                    )

    if digest.hexdigest() != part["sha256"]:
        output.truncate(start)
        raise ValueError(f"SHA-256 mismatch for {part['name']}. Rerun to retry this part.")


def restore(path, url, record):
    """Keep just one partial file per split. Never replace an existing split."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".h5.download")
    if partial.is_symlink() or (partial.exists() and partial.stat().st_nlink != 1):
        raise ValueError(f"Refusing to update a linked partial file at {partial}")
    try:
        with partial.open("r+b" if partial.exists() else "x+b") as output:
            for part in record["parts"]:
                fetch_part(output, url, part)
        verify(partial, record)
        os.link(partial, path)
        partial.unlink()
    except (OSError, HTTPException) as exc:
        raise ValueError(f"Could not save {path}. Rerun to resume. {exc}") from exc


def download(directory, market, split=None, verify_only=False, *, accept_data_license=False):
    """Require explicit agreement for transfers, including resumed downloads."""
    if market not in MANIFESTS:
        raise ValueError(
            "Only CSI 300 and CSI 500 are distributed. Other markets require local splits."
        )

    def install(path, url, record):
        if verify_only or path.exists():
            verify(path, record)
        elif accept_data_license:
            restore(path, url, record)
        else:
            raise ValueError(
                "CSI data are for noncommercial research only. Redistribution is prohibited. "
                f"Read the Data Use Agreement v1.0 at {DATA_LICENSE_URL} and rerun with "
                "--accept-data-license only if you agree."
            )
        print(f"Verified {path} ({record['size']:,} bytes)", flush=True)

    spec = files("transalpha").joinpath(MANIFESTS[market])
    manifest = json.loads(spec.read_text(encoding="utf8"))
    for name, record in manifest["files"].items():
        if split and not name.endswith(f"_{split}.h5"):
            continue
        path = directory / name
        others = [p for p in directory.glob("*_" + name.split("_")[-1]) if p != path]
        if others:
            raise ValueError(f"Found {others[0]}. Choose a separate --data root for this release.")
        install(path, manifest["url"], record)

    if split in (None, "execution"):
        asset = manifest["execution"]
        install(directory / "execution.h5", asset["url"], {**asset, "parts": [asset]})
