"""Recovered initial exploratory pipeline; superseded for scientific evaluation by P0-P11.
See README.md for provenance and limitations.
"""
import argparse
import io
import zipfile
import urllib.request
import csv
from pathlib import Path

URL = (
    "https://zenodo.org/api/records/22645081/"
    "files/Protscape_release_final.zip/content"
)

SIZE = 44691603722


class RemoteZip(io.RawIOBase):

    def __init__(self, url, size):
        self.url = url
        self.size = size
        self.pos = 0
        self.transferred = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        if whence == 0:
            new_pos = offset
        elif whence == 1:
            new_pos = self.pos + offset
        elif whence == 2:
            new_pos = self.size + offset
        else:
            raise ValueError("Invalid whence")

        if new_pos < 0:
            raise ValueError("Negative seek position")

        self.pos = new_pos
        return self.pos

    def read(self, n=-1):
        if self.pos >= self.size:
            return b""

        if n < 0:
            n = self.size - self.pos

        n = min(n, self.size - self.pos)

        if n == 0:
            return b""

        if n > 64 * 1024**2:
            raise RuntimeError("Range request exceeds 64 MiB")

        start = self.pos
        end = start + n - 1

        req = urllib.request.Request(
            self.url,
            headers={
                "Range": f"bytes={start}-{end}",
                "Accept-Encoding": "identity",
                "User-Agent": "Mozilla/5.0",
            },
        )

        with urllib.request.urlopen(req, timeout=60) as response:

            if response.status != 206:
                raise RuntimeError(
                    f"Expected HTTP 206, got {response.status}"
                )

            expected = f"bytes {start}-{end}/{self.size}"

            if response.headers.get("Content-Range") != expected:
                raise RuntimeError("Unexpected Content-Range")

            data = response.read(n + 1)

        if len(data) != n:
            raise RuntimeError("Incomplete range response")

        self.pos += len(data)
        self.transferred += len(data)

        return data


def main():
    parser = argparse.ArgumentParser(description="Inventory a ZIP without extracting its contents")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help="Local downloaded release ZIP")
    source.add_argument("--remote", action="store_true", help="Use HTTP ranges against the release URL")
    parser.add_argument("--url", default=URL)
    parser.add_argument("--size", type=int, default=SIZE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    remote = RemoteZip(args.url, args.size) if args.remote else None
    args.out.mkdir(parents=True, exist_ok=True)
    inventory = args.out / "zenodo_archive_inventory.tsv"

    with zipfile.ZipFile(remote if remote is not None else args.archive) as archive:

        entries = archive.infolist()

        print("===== COMPLETE ARCHIVE INVENTORY =====")
        print(f"Total entries: {len(entries)}")

        with inventory.open("w", encoding="utf-8", newline="") as handle:

            writer = csv.writer(handle, delimiter="\t")

            writer.writerow([
                "path",
                "size_bytes",
                "compressed_bytes",
                "header_offset",
                "crc32",
            ])

            for entry in entries:

                writer.writerow([
                    entry.filename,
                    entry.file_size,
                    entry.compress_size,
                    entry.header_offset,
                    f"{entry.CRC:08x}",
                ])

        print("\n===== BENCHMARK DATA FILES =====")

        for entry in entries:

            path = entry.filename.lower()

            if (
                "/data/downstream_tasks/" in path
                or "/data/paper_source_data/" in path
                or "drugbank" in path
                or "prediction" in path
                or path.endswith(".npz")
            ):
                print(
                    f"{entry.file_size / 1024**2:10.3f} MiB"
                    f" | {entry.filename}"
                )

        print("\n===== DOWNSTREAM CHECKPOINTS =====")

        for entry in entries:

            if "/models/downstream_tasks/" in entry.filename:
                print(
                    f"{entry.file_size / 1024**2:10.3f} MiB"
                    f" | {entry.filename}"
                )

        print("\n===== SUMMARY =====")
        print(f"Inventory saved to: {inventory}")
        if remote is not None:
            print(f"Transferred: {remote.transferred / 1024**2:.4f} MiB")
        else:
            print("Local archive; no HTTP requests")


if __name__ == "__main__":
    main()
