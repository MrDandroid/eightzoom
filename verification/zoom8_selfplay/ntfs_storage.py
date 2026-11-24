"""Transparent per-file NTFS compression: preserve paths, logical bytes and hashes.

Never changes Windows cache, pagefile, CompactOS, directories or model formats.
The caller supplies an explicit scope and expected pre-existing content hash.
"""
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import subprocess
import time
from .campaign import sha


def allocated_data_bytes(path):
    if os.name!='nt':raise OSError('Windows NTFS operation only')
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    function=kernel.GetCompressedFileSizeW
    function.argtypes=[wintypes.LPCWSTR,ctypes.POINTER(wintypes.DWORD)]
    function.restype=wintypes.DWORD
    high=wintypes.DWORD(0);ctypes.set_last_error(0)
    low=function(str(Path(path).resolve()),ctypes.byref(high))
    if low==0xffffffff and ctypes.get_last_error():raise ctypes.WinError(ctypes.get_last_error())
    return (high.value<<32)|low


def compact_executable():
    return Path(os.environ['SystemRoot'])/'System32'/'compact.exe'


def compress_preserving(path,expected_sha256,allowed_root,execute=None):
    original=Path(path);path=original.resolve();root=Path(allowed_root).resolve()
    assert path.is_relative_to(root)and path!=root and path.is_file()and not original.is_symlink()
    started=time.monotonic();before=path.stat();digest=sha(path)
    assert digest==expected_sha256,'Source integrity mismatch; compression was not attempted'
    allocated_before=allocated_data_bytes(path)
    command=[str(compact_executable()),'/C','/Q',str(path)]
    # No /S, /EXE, /CompactOS, /WinDir or directory operation is permitted.
    execution_error=None;exit_code=None;stop_reason=None
    try:
        if execute is None:
            result=subprocess.run(command,capture_output=True,timeout=30)
            exit_code=result.returncode
        else:
            result=execute(command);exit_code=result['exit_code'];stop_reason=result.get('stop_reason')
    except BaseException as error:
        execution_error=error
    # Verify even a cancelled command: NTFS may have compressed only some clusters.
    after=path.stat();digest_after=sha(path);allocated_after=allocated_data_bytes(path)
    assert (before.st_dev,before.st_ino,before.st_size)==(after.st_dev,after.st_ino,after.st_size)
    assert digest_after==expected_sha256,'STOP: logical source bytes changed'
    if execution_error is not None:raise execution_error
    assert exit_code==0 and stop_reason is None,'Compression stopped; verified source remains intact'
    compressed=bool(after.st_file_attributes&0x800)
    assert compressed,'File system did not set FILE_ATTRIBUTE_COMPRESSED'
    return dict(path=str(path),logical_bytes_before=before.st_size,logical_bytes_after=after.st_size,
        sha256_before=digest,sha256_after=digest_after,allocated_data_bytes_before=allocated_before,
        allocated_data_bytes_after=allocated_after,allocated_data_bytes_saved=allocated_before-allocated_after,
        compressed_attribute_after=compressed,command=command,seconds=time.monotonic()-started,
        interpretation='GetCompressedFileSizeW data allocation; not virtual size, RAM usage or an attribution of unrelated device activity. Logical bytes and file identity unchanged. Per-file NTFS attribute is reversible with compact /U when adequate free space exists.')
