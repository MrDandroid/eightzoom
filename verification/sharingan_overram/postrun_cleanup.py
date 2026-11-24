"""Wait read-only for Attempt 2 completion, then explicitly clean its owned file.

Never imports the captured Attempt 1 cleanup defaults as authorization. The
command accepts no alternate filesystem targets and keeps the original deadline.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from . import attempt2
from .control import authorized_deadline, DEADLINE


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def pid_alive(pid):
    import psutil
    return psutil.pid_exists(pid)


def cleanup_once(root, data, explicit_cleanup, *, alive=pid_alive,
                 now=time.time, deadline=None):
    """One attempt; injected roots/callbacks are for isolated fixture tests only."""
    deadline = authorized_deadline() if deadline is None else deadline
    root, data = Path(root).absolute(), Path(data).absolute()
    execution_path = root / 'execution.json'
    if now() >= deadline:
        return dict(status='deadline', cleaned=False, reason='original deadline reached; no deletion authorized')
    if not execution_path.exists():
        return dict(status='waiting_execution', cleaned=False)
    try:
        execution = read(execution_path)
    except json.JSONDecodeError:
        # The controller uses a direct small write, so existence alone does not
        # imply that the complete JSON has reached disk yet.
        return dict(status='waiting_execution', cleaned=False,
                    reason='execution record is not yet complete JSON')
    guard = execution.get('guard_result')
    if not isinstance(guard, dict) or not guard.get('end_utc') or type(guard.get('returncode')) is not int:
        return dict(status='guard_exit_unconfirmed', cleaned=False,
                    original_controller_cleanup=execution.get('cleanup'))
    pids = {}
    if guard.get('pid'):
        pids['guard_wrapper'] = guard['pid']
    for name, filename in [('native', 'target.json'), ('collector', 'collector-process.json')]:
        path = root / filename
        if path.exists():
            value = read(path)
            if value.get('pid'):
                pids[name] = value['pid']
    if any(type(pid) is not int or pid <= 0 for pid in pids.values()):
        raise ValueError('invalid recorded PID')
    active = {name: pid for name, pid in pids.items() if alive(pid)}
    if active:
        return dict(status='recorded_process_active', cleaned=False, active_pids=active,
                    original_controller_cleanup=execution.get('cleanup'))
    if data.is_symlink() or data.is_junction() or data.resolve() != data:
        raise ValueError('owned data directory is a link or does not resolve exactly')
    marker = data / '.eightzoom-owner.json'
    if marker.is_symlink() or not marker.is_file():
        raise ValueError('regular ownership marker required')
    ownership = read(marker)
    if ownership.get('session_root') != str(root):
        raise ValueError('ownership session mismatch')
    dense = data / 'dense.plcp'
    if dense.is_symlink() or dense.is_junction():
        raise ValueError('owned dense fixture is a link')
    if now() >= deadline:
        return dict(status='deadline', cleaned=False, reason='deadline reached before explicit cleanup')
    # Both arguments are explicit: this is the captured-default bug repair.
    result = explicit_cleanup(data_dir=data, path=dense)
    removed = result.get('removed') is True and not dense.exists()
    directory_removed = False
    if removed:
        # Preserve any unexpected file. Recheck marker ownership before removing
        # the exact now-empty owned directory; never perform recursive deletion.
        entries = list(data.iterdir())
        if entries == [marker] and read(marker).get('session_root') == str(root) and now() < deadline:
            marker.unlink()
            data.rmdir()
            directory_removed = True
    return dict(status='cleaned' if removed else 'cleanup_incomplete', cleaned=removed,
                original_controller_cleanup=execution.get('cleanup'),
                explicit_cleanup_result=result, owned_directory_removed=directory_removed,
                confirmed_inactive_pids=pids,
                execution_record_unchanged=True)


def main():
    root, data = attempt2.ROOT, attempt2.DATA
    output = root / 'postrun-cleanup.json'
    if output.exists():
        print(json.dumps(read(output)))
        return 0 if read(output).get('cleaned') else 1
    deadline = authorized_deadline()
    while True:
        if time.time() >= deadline:
            result = dict(status='deadline', cleaned=False,
                          reason='original deadline reached while waiting; active data not deleted')
            break
        try:
            # configure only changes this watcher's process-local module globals.
            c = attempt2.configure()
            result = cleanup_once(root, data, c.owned_cleanup, deadline=deadline)
        except (OSError, ValueError, TypeError) as exc:
            result = dict(status='cleanup_error', cleaned=False, error=repr(exc))
            break
        if result['status'] not in ('waiting_execution', 'recorded_process_active', 'guard_exit_unconfirmed'):
            break
        time.sleep(min(1, max(0, deadline-time.time())))
    result.update(utc=datetime.now(timezone.utc).isoformat(), original_deadline_utc=DEADLINE,
                  root=str(root), data_dir=str(data), budget_reset=False)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result))
    return 0 if result.get('cleaned') else 1


if __name__ == '__main__':
    raise SystemExit(main())
