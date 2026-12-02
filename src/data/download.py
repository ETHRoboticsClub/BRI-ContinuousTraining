import hashlib
import io
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path


@dataclass
class RemoteFile:
    url: str
    name: str
    md5: str | None = None
    unzip: tuple[str, ...] = ()  # zip members to keep (flat in the folder); the zip is deleted
    member: str | None = None  # url is a zip: fetch only this member (HTTP range requests), saved as name


def is_downloaded(file: RemoteFile, folder: Path) -> bool:
    if file.unzip:
        return all((folder / member).exists() for member in file.unzip)
    return (folder / file.name).exists()


HEADERS = {"User-Agent": "emg-dataset-builder"}

RETRY_STATUS = {429, 500, 502, 503, 504}  # rate limited or a server hiccup: wait and ask again
MAX_WAIT_S = 1800  # per request; then it fails and pull_data.py tries it again at the end

def download_file(file: RemoteFile, folder: Path) -> None:
    """file into folder (unzipped, if it says so)."""
    if is_downloaded(file, folder):
        return
    folder.mkdir(parents=True, exist_ok=True)
    part = folder / (file.name + ".part")  # renamed when complete: an interrupted download never looks done
    fetch_http(file, part)

    if file.md5 and md5_of(part) != file.md5:
        part.unlink()
        raise OSError(f"{file.url}: md5 mismatch")
    if file.unzip:
        extract_members(part, folder, file.unzip)
        part.unlink()
    else:
        part.rename(folder / file.name)


# Files on S3 (PhysioNet's open bucket: GRABMyo) are synced folder by folder with the AWS CLI when it is installed:
# one `aws s3 sync` copies a whole folder in parallel, much faster than file by file. Whatever it leaves missing is
# downloaded over HTTP like the other files.
AWS = shutil.which("aws")
S3_HTTPS = re.compile(r"^https://([a-z0-9.-]+)\.s3(?:[.-][a-z0-9-]+)?\.amazonaws\.com/(.+)$")


def s3_folders(files: list[RemoteFile]) -> dict[str, list[RemoteFile]]:
    """s3://<bucket>/<folder> -> its files, for the files hosted on S3 (empty without the AWS CLI)."""
    folders = {}
    for file in files:
        match = S3_HTTPS.match(file.url)
        if AWS is None or file.member or file.unzip or not match:
            continue
        bucket, key = match.groups()
        folder, name = urllib.parse.unquote(key).rsplit("/", 1)
        if name == file.name:
            folders.setdefault(f"s3://{bucket}/{folder}", []).append(file)
    return folders


def sync_s3(source: str, files: list[RemoteFile], folder: Path) -> bool:
    """aws s3 sync of these files of a public S3 folder into `folder`; False when it fails."""
    folder.mkdir(parents=True, exist_ok=True)
    only = [arg for file in files for arg in ("--include", file.name)]
    command = [AWS, "s3", "sync", source, str(folder), "--exclude", "*", *only, "--only-show-errors",
               "--no-sign-request"]
    return subprocess.run(command, capture_output=True).returncode == 0


def fetch_http(file: RemoteFile, part: Path, retries: int = 3) -> None:
    for attempt in range(1, retries + 1):
        try:
            if file.member:
                fetch_member(file.url, file.member, part)
            else:
                fetch(file.url, part)
            return
        except Exception:
            part.unlink(missing_ok=True)
            if attempt == retries:
                raise
            time.sleep(5 * attempt)


def open_url(request: urllib.request.Request):
    """urlopen, waiting out rate limits (429) and server errors: as long as the server's Retry-After says, else 30 s
    doubling up to 10 min, MAX_WAIT_S in all."""
    delay, waited = 30.0, 0.0
    while True:
        try:
            return urllib.request.urlopen(request, timeout=60)
        except urllib.error.HTTPError as error:
            if error.code not in RETRY_STATUS or waited >= MAX_WAIT_S:
                raise
            wait = retry_after(error) or delay
            print(f"  wait   {wait:.0f} s: {error.code} from {urllib.parse.urlparse(request.full_url).netloc}",
                  flush=True)
            time.sleep(wait)
            waited += wait
            delay = min(2 * delay, 600)


def retry_after(error: urllib.error.HTTPError) -> float | None:
    """The server's Retry-After, in seconds (it is either seconds or a date)."""
    value = error.headers.get("Retry-After") if error.headers else None
    if not value:
        return None
    if value.isdigit():
        return float(value)
    try:
        return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
    except (TypeError, ValueError):
        return None


def fetch(url: str, dest: Path) -> None:
    request = urllib.request.Request(url, headers=HEADERS)
    with open_url(request) as response, open(dest, "wb") as out:
        shutil.copyfileobj(response, out, 8 << 20)
        expected = response.headers.get("Content-Length")
    if expected is not None and dest.stat().st_size != int(expected):
        raise OSError(f"{url}: truncated download ({dest.stat().st_size} of {expected} bytes)")


class HTTPRange(io.RawIOBase):
    """A remote file read with HTTP range requests: enough for zipfile to read one member of a large archive."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        with open_url(urllib.request.Request(url, method="HEAD", headers=HEADERS)) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buffer) -> int:
        n = min(len(buffer), self.size - self.pos)
        if n <= 0:
            return 0
        headers = {**HEADERS, "Range": f"bytes={self.pos}-{self.pos + n - 1}"}
        with open_url(urllib.request.Request(self.url, headers=headers)) as r:
            if r.status != 206:
                raise OSError(f"{self.url}: the server ignores range requests")
            data = r.read()
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch_member(url: str, member: str, dest: Path) -> None:
    """One member of a remote zip, without downloading the archive."""
    with zipfile.ZipFile(io.BufferedReader(HTTPRange(url), buffer_size=8 << 20)) as z:
        with z.open(member) as src, open(dest, "wb") as out:
            shutil.copyfileobj(src, out, 8 << 20)


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_members(archive: Path, folder: Path, members: tuple[str, ...]) -> None:
    missing = set(members)
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            name = Path(entry.filename).name
            if name not in missing:
                continue
            tmp = folder / (name + ".part")
            with z.open(entry) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, 8 << 20)
            tmp.rename(folder / name)
            missing.discard(name)
    if missing:
        raise FileNotFoundError(f"{archive.name} lacks {sorted(missing)}")
