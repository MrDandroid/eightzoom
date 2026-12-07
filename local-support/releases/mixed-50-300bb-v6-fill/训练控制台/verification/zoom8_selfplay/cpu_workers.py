"""Read-only CPU estimate, including default cross-group Windows affinity.

Full primary-group masks do not prove absence of job/CPU-set restrictions;
server-scale performance and topology still require measurement on that host.
"""
import sys
import psutil


def group_limit(estimate,total,process_mask,system_mask,groups,modern_windows):
    if not 0<estimate or not 0<total:
        raise ValueError('CPU count must be positive')
    # Win11/Server2022 default affinity spans groups. A full primary-group mask
    # must not silently clamp an80-CPU host to the primary group's64 CPUs.
    if modern_windows and groups>1 and process_mask==system_mask and system_mask:
        return total
    pinned=process_mask.bit_count() if process_mask else estimate
    return max(1,min(estimate,total,pinned))


def available_workers():
    total=psutil.cpu_count(logical=True) or 1
    estimate=total
    try:
        estimate=min(total,len(psutil.Process().cpu_affinity()) or total)
    except (AttributeError,NotImplementedError,psutil.Error):
        pass
    if sys.platform=='win32':
        import ctypes as c
        k=c.WinDLL('kernel32',use_last_error=True)
        k.GetActiveProcessorCount.argtypes=[c.c_ushort];k.GetActiveProcessorCount.restype=c.c_ulong
        k.GetActiveProcessorGroupCount.restype=c.c_ushort
        k.GetCurrentProcess.restype=c.c_void_p
        k.GetProcessAffinityMask.argtypes=[c.c_void_p,c.POINTER(c.c_size_t),c.POINTER(c.c_size_t)]
        k.GetProcessAffinityMask.restype=c.c_int
        active=k.GetActiveProcessorCount(0xffff);groups=k.GetActiveProcessorGroupCount()
        p,s=c.c_size_t(),c.c_size_t()
        if active and groups and k.GetProcessAffinityMask(k.GetCurrentProcess(),c.byref(p),c.byref(s)):
            class Version(c.Structure):
                _fields_=[('size',c.c_ulong),('major',c.c_ulong),('minor',c.c_ulong),
                          ('build',c.c_ulong),('platform',c.c_ulong),('service',c.c_ushort*128)]
            v=Version();v.size=c.sizeof(v)
            query=c.WinDLL('ntdll').RtlGetVersion
            query.argtypes=[c.POINTER(Version)];query.restype=c.c_long
            modern=query(c.byref(v))>=0 and v.build>=20348
            return group_limit(estimate,active,p.value,s.value,groups,modern)
    return estimate
