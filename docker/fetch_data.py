"""Fetch the SeasonDepth validation set (figshare 14731323) into the evaluator's layout.

The figshare archive stores depth.zip and RGB.zip uncompressed, so single images can be
read with HTTP range requests: a subset does not need the whole 10.8 GB download.

Output: <out>/images/all/*.jpg and <out>/depth/all/*.png.  The published archive is grouped
by environment, not by slice, so all images go to one folder ("all"); evaluation.py derives
the environment from the file name.
"""
import argparse
import io
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor

import requests

URL = "https://ndownloader.figshare.com/files/28301739"
TIMEOUT = 120


class HttpSource:
    """Random access to a remote file."""

    def __init__(self, url):
        self.url = url
        self.session = requests.Session()
        reply = self.session.get(url, headers={"Range": "bytes=0-0"}, timeout=TIMEOUT)
        reply.raise_for_status()
        self.size = int(reply.headers["Content-Range"].split("/")[1])

    def read_at(self, start, length):
        headers = {"Range": f"bytes={start}-{start + length - 1}"}
        error = None
        for _ in range(5):
            try:
                reply = self.session.get(self.url, headers=headers, timeout=TIMEOUT)
                reply.raise_for_status()
                if len(reply.content) == length:
                    return reply.content
            except requests.RequestException as exc:
                error = exc
        raise OSError(f"cannot read {length} bytes at {start}: {error}")


class FileSource:
    """Random access to a local file (thread-safe)."""

    def __init__(self, path):
        self.descriptor = os.open(path, os.O_RDONLY)
        self.size = os.fstat(self.descriptor).st_size

    def read_at(self, start, length):
        return os.pread(self.descriptor, length, start)


class Window(io.RawIOBase):
    """Seekable view of a byte range of a source, usable by zipfile."""

    def __init__(self, source, start, size):
        super().__init__()
        self.source, self.start, self.size, self.position = source, start, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = base + offset
        return self.position

    def readinto(self, buffer):
        length = min(len(buffer), self.size - self.position)
        if length <= 0:
            return 0
        data = self.source.read_at(self.start + self.position, length)
        buffer[:len(data)] = data
        self.position += len(data)
        return len(data)


def data_offset(source, info, base=0):
    """Position of the data of a zip member (after its local header)."""
    header = source.read_at(base + info.header_offset, 30)
    name_length = int.from_bytes(header[26:28], "little")
    extra_length = int.from_bytes(header[28:30], "little")
    return base + info.header_offset + 30 + name_length + extra_length


def open_zip(source, start, size, buffer_size):
    return zipfile.ZipFile(io.BufferedReader(Window(source, start, size), buffer_size))


def read_member(source, base, info):
    """Read one member with a single request (local header size is bounded by 1 KB here)."""
    raw = source.read_at(base + info.header_offset,
                         min(info.compress_size + 1024, source.size - base - info.header_offset))
    begin = 30 + int.from_bytes(raw[26:28], "little") + int.from_bytes(raw[28:30], "little")
    data = raw[begin:begin + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zipfile.zlib.decompress(data, -15)
    if zipfile.crc32(data) != info.CRC:
        raise OSError(f"bad CRC: {info.filename}")
    return data


def fetch(out, every=50, archive=None, workers=3):
    """Write every N-th validation image (sorted by environment, camera, name) and its depth."""
    source = FileSource(archive) if archive else HttpSource(URL)
    outer = open_zip(source, 0, source.size, 1 << 16)
    members, base = {}, {}
    for key, name in (("depth", "SeasonDepth_testset/depth.zip"), ("images", "SeasonDepth_testset/RGB.zip")):
        info = outer.getinfo(name)
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"{name} is compressed, cannot be read in place")
        base[key] = data_offset(source, info)
        inner = open_zip(source, base[key], info.file_size, 1 << 22)
        files = [m for m in inner.infolist() if m.filename.endswith((".png", ".jpg"))]
        members[key] = {os.path.splitext(os.path.basename(m.filename))[0]: m for m in files}
        os.makedirs(os.path.join(out, key, "all"), exist_ok=True)
        print(f"[data] {name}: {len(files)} images, {len(members[key])} distinct names", flush=True)
    common = [s for s in members["depth"] if s in members["images"]]
    common.sort(key=lambda s: members["depth"][s].filename)
    chosen = common[::every]
    print(f"[data] {len(common)} images with depth, using {len(chosen)} (every {every})", flush=True)

    def job(item):
        key, stem = item
        info = members[key][stem]
        path = os.path.join(out, key, "all", os.path.basename(info.filename))
        if not (os.path.exists(path) and os.path.getsize(path) == info.file_size):
            with open(path, "wb") as handle:
                handle.write(read_member(source, base[key], info))

    with ThreadPoolExecutor(workers) as pool:
        for _ in pool.map(job, [(k, s) for s in chosen for k in ("images", "depth")]):
            pass
    return len(common), chosen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--every", type=int, default=50)
    parser.add_argument("--archive", help="local SeasonDepth_testset.zip instead of the network")
    options = parser.parse_args()
    fetch(options.out, options.every, options.archive)
