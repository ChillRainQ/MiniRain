"""Iterate original JSONL rows in a reproducible shuffled order."""

from array import array
from bisect import bisect_right
from collections import OrderedDict
import mmap
import os

import numpy as np


def sequential_rows(sources):
    """Read each source in order and retain the byte offset of each row."""
    for index, source in enumerate(sources):
        print(f'[Index {index + 1}/{len(sources)}] {source}', flush=True)
        offset = 0
        with source.open('rb') as handle:
            for raw in handle:
                yield index, offset, raw
                offset += len(raw)


def shuffled_rows(sources, seed):
    """Shuffle byte offsets globally, keeping corpus text on disk."""
    offsets = array('Q')
    starts = []
    end = 0
    for index, source in enumerate(sources, 1):
        print(f'[Index {index}/{len(sources)}] {source}', flush=True)
        starts.append(end)
        with source.open('rb') as handle:
            for line in handle:
                offsets.append(end)
                end += len(line)

    np.random.Generator(np.random.PCG64(seed)).shuffle(np.frombuffer(offsets, dtype='<u8'))
    mappings = OrderedDict()
    try:
        for position in offsets:
            index = bisect_right(starts, position) - 1
            offset = position - starts[index]
            mapping = mappings.pop(index, None)
            if mapping is None:
                if len(mappings) == 32:
                    mappings.popitem(last=False)[1].close()
                with sources[index].open('rb') as handle:
                    limit = starts[index + 1] if index + 1 < len(starts) else end
                    if os.fstat(handle.fileno()).st_size != limit - starts[index]:
                        raise ValueError(f'JSONL source size changed after indexing: {sources[index]}')
                    mapping = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
            mappings[index] = mapping
            mapping.seek(offset)
            yield index, offset, mapping.readline()
    finally:
        for mapping in mappings.values():
            mapping.close()
