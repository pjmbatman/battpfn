"""Released files (weights, evaluation records) and their installation into data/.

The files are archived on Zenodo (https://doi.org/10.5281/zenodo.25155076) and downloaded from there. A local copy
(the "bundle") with the layout

    weights/ records/ SHA256SUMS README.md

and are installed with `--from-dir <bundle>` (copy, or `--link` for symbolic links); every file is checked against
SHA256SUMS.
"""
import hashlib, os, shutil, urllib.request, zipfile

from . import paths

# ---- Zenodo data record -------------------------------------------------------------------------------------------
ZENODO_DOI = "10.5281/zenodo.25155076"
ZENODO_RECORD_URL = "https://zenodo.org/records/25155076/files"
ARCHIVES = {"weights": "weights.zip", "records": "records.zip"}   # files of the Zenodo record
# --------------------------------------------------------------------------------------------------------------------

TARGET = {"weights": paths.WEIGHTS, "records": paths.RECORDS, "real": paths.REAL}


def sha256(p, bs=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(bs), b""): h.update(b)
    return h.hexdigest()


def read_sums(bundle):
    sums = {}
    for line in open(os.path.join(bundle, "SHA256SUMS")):
        if line.strip():
            h, rel = line.strip().split(None, 1); sums[rel] = h
    return sums


def install_from_dir(bundle, groups, link=False, verify=True, log=print):
    """Install the groups (weights / records / real) of a local bundle folder into data/."""
    sums = read_sums(bundle) if os.path.exists(os.path.join(bundle, "SHA256SUMS")) else None
    if verify and sums is None:
        raise FileNotFoundError(f"{bundle}/SHA256SUMS not found (use --no-verify to skip the check)")
    n = 0
    for g in groups:
        src_root = os.path.join(bundle, g)
        if not os.path.isdir(src_root):
            raise FileNotFoundError(f"{src_root} not found")
        for root, _, files in os.walk(src_root):
            for f in files:
                src = os.path.join(root, f); rel = os.path.relpath(src, bundle)
                if verify:
                    if rel not in sums: raise ValueError(f"{rel} is not listed in SHA256SUMS")
                    if sha256(src) != sums[rel]: raise ValueError(f"checksum mismatch: {rel}")
                dst = os.path.join(TARGET[g], os.path.relpath(src, src_root))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if os.path.lexists(dst): os.remove(dst)
                os.symlink(os.path.abspath(src), dst) if link else shutil.copyfile(src, dst)
                n += 1
        log(f"{g}: installed into {TARGET[g]}")
    log(f"{n} files {'linked' if link else 'copied'}{', checksums verified' if verify else ''}")


def download(groups, log=print):
    """Download and unpack the groups from the Zenodo record."""
    if not ZENODO_RECORD_URL:
        raise SystemExit("No Zenodo record URL set: install a local copy with --from-dir <folder>.")
    tmp = paths.DATA / "downloads"; tmp.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(f"{ZENODO_RECORD_URL}/SHA256SUMS", tmp / "SHA256SUMS")
    for g in groups:
        z = tmp / ARCHIVES[g]
        if not z.exists():
            log(f"downloading {ARCHIVES[g]} ..."); urllib.request.urlretrieve(f"{ZENODO_RECORD_URL}/{ARCHIVES[g]}?download=1", z)
        with zipfile.ZipFile(z) as f: f.extractall(tmp)
    install_from_dir(str(tmp), groups, log=log)
