"""How an evaluation is split into shards, and where each shard's files go.

Kept free of heavy imports: ``shearnet-pipeline status`` counts shards on the
login node.
"""
from pathlib import Path

import numpy as np


def shard_count(config):
    """How many shards the catalog rows are split into (never more than rows)."""
    return max(1, min(int(config.get("evaluation.shards")),
                      int(config.get("evaluation.nobj"))))


def shard_rows(config, index):
    """The catalog rows of shard ``index``: a contiguous range."""
    n, count = int(config.get("evaluation.nobj")), shard_count(config)
    if not 0 <= index < count:
        raise IndexError(f"shard {index} of {count}")
    return np.arange(index * n // count, (index + 1) * n // count)


def rendered_path(output, index):
    """The rendered shard: its noisy galaxy and PSF stamps and their TRUTH rows."""
    return Path(output) / "render" / f"shard-{index:04d}.h5"


def tables_path(output, index):
    """The prepared shard: its TRUTH, STAMP and NGMIX rows."""
    return Path(output) / "prepare" / f"shard-{index:04d}.h5"


def images_path(output, index):
    """The prepared shard's stamps, for ShearNet."""
    return Path(output) / "prepare" / f"images-{index:04d}.h5"


def predictions_path(output, index):
    """ShearNet's measurements of the shard."""
    return Path(output) / "shearnet" / f"shard-{index:04d}.h5"
