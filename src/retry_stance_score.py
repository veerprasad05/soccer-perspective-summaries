"""Resume a final-study scoring shard after a rejected stance response."""
import sys

from .final_study.__main__ import main as run_stage


def run_with_retries(run):
    # Each successful request is already checkpointed, including requests earlier
    # in the same match. Re-entering the stage retries the first missing request.
    for attempt in range(1, 4):
        try:
            return run()
        except ValueError as exc:
            if str(exc) != "Judge rating violates the stance rubric" or attempt == 3:
                raise
            print(f"Luna returned an invalid stance rating. Resuming from cache "
                  f"(attempt {attempt + 1}/3).", file=sys.stderr, flush=True)


if __name__ == "__main__":
    run_with_retries(run_stage)
