"""Tiny deterministic concurrency reproduction against the unmodified V2 guard.

Only a new TemporaryDirectory is mutated. The walk is paused after directory
enumeration, a real writer atomically replaces the enumerated temporary file,
and the original tree_sizes function resumes. This establishes the mechanism;
attempt1 did not retain a traceback, so it cannot establish its exact pathname.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import threading
import traceback
from unittest.mock import patch
from verification.sharingan_large import guard


def reproduce():
    original_walk = os.walk
    enumerated, replaced = threading.Event(), threading.Event()
    errors = []
    with tempfile.TemporaryDirectory(prefix='eightzoom-guard-race-') as temporary:
        root = Path(temporary)
        source, destination = root / 'progress.json.tmp', root / 'progress.json'
        source.write_bytes(b'{"queries":1}\n')

        def writer():
            try:
                if not enumerated.wait(2):
                    raise RuntimeError('enumeration schedule timed out')
                os.replace(source, destination)
            except BaseException as exc:
                errors.append(repr(exc))
            finally:
                replaced.set()

        def scheduled_walk(*args, **kwargs):
            for directory, directories, files in original_walk(*args, **kwargs):
                if source.name in files:
                    enumerated.set()
                    if not replaced.wait(2):
                        raise RuntimeError('atomic replacement timed out')
                yield directory, directories, files

        thread = threading.Thread(target=writer, daemon=True)
        thread.start()
        try:
            with patch.object(guard.os, 'walk', scheduled_walk):
                guard.tree_sizes(root)
        except FileNotFoundError as exc:
            result = dict(reproduced=True, exception_type=type(exc).__name__,
                          exception_repr=repr(exc), exception_str=str(exc),
                          vanished_path=exc.filename, traceback=traceback.format_exc())
        else:
            result = dict(reproduced=False)
        finally:
            thread.join(timeout=2)
        if thread.is_alive() or errors:
            raise RuntimeError(f'writer failure: alive={thread.is_alive()} errors={errors}')
        result.update(utc=datetime.now(timezone.utc).isoformat(),
                      original_guard_path=str(Path(guard.__file__).resolve()),
                      enumerated_temporary_path=str(source),
                      atomic_replacement_destination=str(destination),
                      temporary_missing_after_replace=not source.exists(),
                      destination_exists=destination.exists(), bytes_written=14,
                      mechanism='os.walk captures temporary filename; writer atomically renames it; original tree_sizes stats stale name',
                      limit='Deterministic valid schedule reproduces mechanism; exact live attempt1 pathname is unknown because only repr(exception) was logged',
                      recommended_fix='New adapter only: bounded whole-scan retry solely for Win32/Python missing-file errors; rescan all roots, cap attempts/time, fail closed on persistence or any other exception. Do not ignore missing files, permission errors, or invalid allocation queries.')
        return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    value = reproduce()
    if args.save:
        with args.save.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2)
            stream.write('\n')
    print(json.dumps(value, ensure_ascii=False))
    raise SystemExit(0 if value['reproduced'] else 1)
