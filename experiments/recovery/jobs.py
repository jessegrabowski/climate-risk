"""The recovery jobs, in the order they are handed to workers: ``python jobs.py <worker> <workers>`` prints one worker's."""

import sys

SIZE = [f"size_main_{k}" for k in range(20)] + [f"size_random_{k}" for k in (0, 5, 10, 15, 19)]
COUNT = [f"count_main_{k}" for k in range(20)] + [
    f"count_{m}_{k}" for m in ("null", "trend", "noyear") for k in range(5)
]


def ordered() -> list[str]:
    """Counts and sizes interleaved so that every worker gets a similar load."""
    out, a, b = [], list(COUNT), list(SIZE)
    while a or b:
        out += [a.pop(0) for _ in range(min(2, len(a)))] + [b.pop(0) for _ in range(min(1, len(b)))]
    return out


if __name__ == "__main__":
    worker, workers = int(sys.argv[1]), int(sys.argv[2])
    print(" ".join(ordered()[worker::workers]))
