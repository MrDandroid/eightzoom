"""Prepare an isolated exact-source copy; no edits to cache or production."""
import difflib
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path('experiments/generated/sharingan-runtime-v1')
SOURCE=Path('C:/Users/Administrator/.codex/cache/eightzoom-research/poker-sharingan-main')
COMMIT='6a11d9b4e44e4819ed5eacb53552118ed1374f1b'
def main():
    expected=json.loads(Path('experiments/progressive-pluribus-phase0/source-cache-verification.json').read_bytes())
    assert expected['commit']==COMMIT
    for f in expected['files']:
        data=(SOURCE/f['path']).read_bytes()
        assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==f['expected'],f['path']
    target=ROOT/'upstream'
    if target.exists():raise RuntimeError('existing scratch copy must not be overwritten')
    shutil.copytree(SOURCE,target,ignore=shutil.ignore_patterns('target','.git'))
    relative='sharingan-1/blueprint/src/compact.rs';p=target/relative;original=p.read_text(encoding='utf-8')
    changed=original.replace('use std::os::fd::AsRawFd;','#[cfg(unix)]\nuse std::os::fd::AsRawFd;').replace('use std::os::unix::fs::FileExt;','#[cfg(unix)]\nuse std::os::unix::fs::FileExt;\n#[cfg(windows)]\nuse crate::windows_compat::FileExt;')
    start=changed.index('extern "C" {');end=changed.index('// ---------------------------------------------------------------------------------------\n// Quantisation',start)
    block=changed[start:end];a=block.index('#[derive(Clone, Copy, Debug)]');b=block.index('/// Read-only private mapping',a)
    advice=block[a:b];unix=block[:a]+block[b:]
    changed=changed[:start]+advice+'#[cfg(unix)]\nmod unix_mapping {\nuse super::*;\n'+unix+'}\n#[cfg(unix)]\npub use unix_mapping::Mmap;\n#[cfg(windows)]\npub use crate::windows_compat::Mmap;\n\n'+changed[end:]
    p.write_bytes(changed.encode())
    patches=[(relative,original,changed)]
    relative='sharingan-1/blueprint/src/snapshot.rs';p=target/relative;original=p.read_text(encoding='utf-8')
    changed=original.replace('use std::os::unix::fs::FileExt;','#[cfg(unix)]\nuse std::os::unix::fs::FileExt;\n#[cfg(windows)]\nuse crate::windows_compat::FileExt;')
    p.write_bytes(changed.encode());patches.append((relative,original,changed))
    p=target/'sharingan-1/blueprint/src/lib.rs';original=p.read_text(encoding='utf-8');changed=original+'\n#[cfg(windows)]\npub mod windows_compat;\n'
    p.write_bytes(changed.encode());patches.append(('sharingan-1/blueprint/src/lib.rs',original,changed))
    shutil.copyfile('verification/sharingan_runtime/windows_compat.rs',target/'sharingan-1/blueprint/src/windows_compat.rs')
    # Minimal facade retains actual upstream menu/policy/Compact bridge without unrelated network adapters.
    facade=ROOT/'runtime-bench';(facade/'src').mkdir(parents=True)
    for name in ['bp.rs','policy.rs','compact.rs']:shutil.copyfile(SOURCE/'arena/bench/src'/name,facade/'src'/name)
    (facade/'src/lib.rs').write_bytes(b'pub mod bp;\npub mod policy;\npub mod compact;\n')
    cargo='''[package]\nname="runtime-bench"\nversion="0.1.0"\nedition="2021"\n[workspace]\n[dependencies]\ncards={path="../upstream/engine/cards"}\nnlhe={path="../upstream/engine/nlhe"}\nblueprint={path="../upstream/sharingan-1/blueprint"}\nabstraction={path="../upstream/sharingan-1/abstraction"}\nrayon="1.12"\n'''
    (facade/'Cargo.toml').write_bytes(cargo.encode())
    patch=''.join(''.join(difflib.unified_diff(a.splitlines(True),b.splitlines(True),fromfile='a/'+name,tofile='b/'+name)) for name,a,b in patches)
    (ROOT/'os-only.patch').write_bytes(patch.encode())
    # Prove actual Compact lookup and integer/f32 extraction body was not changed.
    before=(SOURCE/'sharingan-1/blueprint/src/compact.rs').read_text(encoding='utf-8')
    after=(target/'sharingan-1/blueprint/src/compact.rs').read_text(encoding='utf-8')
    untouched='/// Quantise a distribution'
    assert before[before.index(untouched):]==after[after.index(untouched):]
    result={'commit':COMMIT,'source_blobs_verified':len(expected['files']),'existing_files_changed_in_scratch':[x[0] for x in patches],
      'new_os_shim':'sharingan-1/blueprint/src/windows_compat.rs','query_quantization_and_builder_bodies_unchanged':True,'original_source_untouched':True,'scratch':str(target)}
    (ROOT/'preparation.json').write_bytes((json.dumps(result,indent=2)+'\n').encode());print(json.dumps(result))
if __name__=='__main__':main()
