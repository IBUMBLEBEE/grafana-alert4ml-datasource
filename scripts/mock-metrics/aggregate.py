"""Regenerate the bundled 5-minute HTTP counts from local public archives.

Run with LC_ALL=C. No request strings or client identifiers are written.
"""
import argparse
import csv
import gzip
import re
import struct
import zipfile
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path

# The first quoted field is the request. Allow escaped characters inside it.
LOG = re.compile(rb'^[^\[]*\[([^\]]+)\] "(?:[^"\\]|\\.)*" (\d{3}) (\d+|-)(?:\s|$)')
RECORD = struct.Struct(">I8xIxB2x")


@lru_cache(maxsize=4096)
def minute(date, zone):
    return int(datetime.strptime(date + zone, "%d/%b/%Y:%H:%M %z").timestamp())


def access(lines):
    skipped = 0
    for line in lines:
        match = LOG.match(line)
        if not match:
            skipped += 1
            continue
        stamp, status, size = match.groups()
        stamp = stamp.decode("ascii")
        yield (minute(stamp[:17], stamp[20:]), 0 if size == b"-" else int(size), int(status) // 100)
    print(f"{skipped} unparsed lines")


def worldcup(directory):
    # The eight day-46 shards are one continuous stream, including midnight
    # at the end of the day. Use (start, end] bins for this source only.
    for i in range(1, 9):
        with gzip.open(directory / f"wc_day46_{i}.gz") as f:
            while block := f.read(65536 * RECORD.size):
                for stamp, size, status in RECORD.iter_unpack(block):
                    code = status & 63  # ITA src/definitions.h, not literal HTTP status
                    group = 4 if 15 <= code <= 30 else 5 if 31 <= code <= 36 else 0
                    yield stamp - 1, 0 if size == 0xffffffff else size, group


def write(name, records):
    buckets = defaultdict(lambda: [0, 0, 0, 0])
    for stamp, size, group in records:
        bucket = buckets[stamp // 300]
        bucket[0] += 1
        bucket[1] += size
        bucket[2] += group == 4
        bucket[3] += group == 5
    start, end = min(buckets), max(buckets)
    with (Path(__file__).parent / 'fixtures' / (name + '.csv')).open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['timestamp_ms', 'requests', 'bytes', '4xx', '5xx'])
        for index in range(start, end + 1):
            writer.writerow([index * 300000, *buckets[index]])
    print(name, len(buckets), 'bins, totals', list(map(sum, zip(*buckets.values()))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['zanbil', 'worldcup98', 'elastic-apache'])
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    if args.dataset == 'worldcup98':
        write(args.dataset, worldcup(args.source))
    elif args.dataset == 'zanbil':
        with zipfile.ZipFile(args.source) as archive, archive.open('access.log') as f:
            write(args.dataset, access(f))
    else:
        with args.source.open('rb') as f:
            write(args.dataset, access(f))
