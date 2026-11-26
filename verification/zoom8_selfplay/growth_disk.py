"""Windows per-file allocated storage; bytes visible to native readers unchanged."""
import ctypes,os,subprocess,msvcrt
from pathlib import Path
from ctypes import wintypes

class StandardInfo(ctypes.Structure):
    _fields_=[('AllocationSize',ctypes.c_longlong),('EndOfFile',ctypes.c_longlong),('NumberOfLinks',wintypes.DWORD),
        ('DeletePending',ctypes.c_ubyte),('Directory',ctypes.c_ubyte)]

def allocation_bytes(path):
    path=Path(path);stat=path.stat()
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    if not stat.st_file_attributes&(0x800|0x200):
        fn=kernel.GetFileInformationByHandleEx
        fn.argtypes=[wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD];fn.restype=wintypes.BOOL
        info=StandardInfo()
        with path.open('rb')as stream:
            if not fn(msvcrt.get_osfhandle(stream.fileno()),1,ctypes.byref(info),ctypes.sizeof(info)):raise ctypes.WinError(ctypes.get_last_error())
        # Resident/small NTFS records are conservatively charged at least4KiB.
        return max(info.AllocationSize,((stat.st_size+4095)//4096)*4096)
    fn=kernel.GetCompressedFileSizeW
    fn.argtypes=[wintypes.LPCWSTR,ctypes.POINTER(wintypes.DWORD)];fn.restype=wintypes.DWORD
    high=wintypes.DWORD();ctypes.set_last_error(0)
    low=fn(str(Path(path).resolve()),ctypes.byref(high));error=ctypes.get_last_error()
    if low==0xffffffff and error:raise ctypes.WinError(error)
    return (high.value<<32)|low

def allocated_tree(root):
    root=Path(root)
    if not root.is_dir():raise FileNotFoundError(root)
    def fail(error):raise error
    seen=set();total=0
    for base,dirs,files in os.walk(root,followlinks=False,onerror=fail):
        dirs[:]=[n for n in dirs if not (Path(base)/n).is_junction() and not (Path(base)/n).is_symlink()]
        for n in files:
            p=Path(base)/n
            try:
                s=p.stat();key=(s.st_dev,s.st_ino)
                if key not in seen:total+=allocation_bytes(p);seen.add(key)
            except FileNotFoundError:continue
    return total

def mark_inheritable(directory):
    # Existing policy bytes are never rewritten by this directory-only mark.
    p=Path(directory).resolve()
    if not p.is_dir() or p.drive.upper()!='E:':raise ValueError('existing canonical E directory required')
    subprocess.run(['compact.exe','/C','/Q',str(p).removeprefix('\\\\?\\')],check=True,capture_output=True,timeout=60)
    kernel=ctypes.WinDLL('kernel32',use_last_error=True);fn=kernel.GetFileAttributesW
    fn.argtypes=[wintypes.LPCWSTR];fn.restype=wintypes.DWORD
    attributes=fn(str(p))
    if attributes==0xffffffff:raise ctypes.WinError(ctypes.get_last_error())
    if not attributes&0x800:raise OSError('directory compression attribute did not persist')
