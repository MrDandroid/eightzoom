use ring::digest::{Context, SHA256};
use std::ffi::{c_void, CStr};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::mem::{align_of, size_of};
use std::path::{Path, PathBuf};
use zoom8_mccfr::hot_bench_abi::{Answer, Api, Descriptor, Hit, Op, RunFn};

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

pub struct Images(PathBuf);

impl Images {
    pub fn create() -> io::Result<Self> {
        let pid = std::process::id();
        for n in 0_u64.. {
            let dir = std::env::temp_dir().join(format!("v7-bench-{pid}-{n}"));
            let builder = fs::DirBuilder::new();
            #[cfg(unix)]
            let builder = {
                use std::os::unix::fs::DirBuilderExt;
                let mut builder = builder;
                builder.mode(0o700);
                builder
            };
            match builder.create(&dir) {
                Ok(()) => return Ok(Self(dir)),
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }
        unreachable!()
    }

    pub fn load(&self, source: &Path, generation: u64) -> io::Result<Module> {
        if !source.is_absolute() || !source.is_file() {
            return Err(invalid(
                "expected an absolute path to a regular local module",
            ));
        }
        // Give the OS loader a distinct file identity, even if a compiler
        // overwrites the original build output while its prior version runs.
        let path = self.0.join(format!(
            "module-{generation}.{}",
            std::env::consts::DLL_EXTENSION
        ));
        let mut input = File::open(source)?;
        let image = Image(path);
        let mut output = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&image.0)?;
        let mut digest = Context::new(&SHA256);
        let mut buffer = [0u8; 64 * 1024];
        loop {
            let n = input.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            output.write_all(&buffer[..n])?;
            digest.update(&buffer[..n]);
        }
        drop(output);
        let sha256 = digest
            .finish()
            .as_ref()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let library = Library(platform::open(&image.0)?);
        let address = platform::symbol(library.0, c"v7_bench_kernel_v1")?;
        // Modules are trusted native code. The exported function returns a
        // static descriptor whose lifetime is bounded by the library handle.
        let get: unsafe extern "C" fn() -> *const Descriptor =
            unsafe { std::mem::transmute(address) };
        let ptr = unsafe { get() };
        if ptr.is_null() || (ptr as usize) % align_of::<Descriptor>() != 0 {
            return Err(invalid("invalid descriptor address"));
        }
        let header = ptr.cast::<u32>();
        if unsafe { header.read() != 1 || header.add(1).read() as usize != size_of::<Descriptor>() }
        {
            return Err(invalid("incompatible module ABI or descriptor size"));
        }
        let d = unsafe { &*ptr };
        if d.table_layout != 1
            || d.reserved != 0
            || d.api_size as usize != size_of::<Api>()
            || d.op_size as usize != size_of::<Op>()
            || d.answer_size as usize != size_of::<Answer>()
            || d.hit_size as usize != size_of::<Hit>()
        {
            return Err(invalid("incompatible packed-table layout or operation ABI"));
        }
        let name = CStr::from_bytes_until_nul(&d.name)
            .map_err(|_| invalid("unterminated module name"))?
            .to_str()
            .map_err(|_| invalid("invalid module name"))?;
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_graphic() || b == b' ') {
            return Err(invalid("invalid module name"));
        }
        Ok(Module {
            name: name.to_owned(),
            sha256,
            run: d.run.ok_or_else(|| invalid("missing run function"))?,
            _library: library,
            _image: image,
        })
    }
}

impl Drop for Images {
    fn drop(&mut self) {
        let _ = fs::remove_dir(&self.0);
    }
}
struct Image(PathBuf);
impl Drop for Image {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
struct Library(*mut c_void);
impl Drop for Library {
    fn drop(&mut self) {
        unsafe { platform::close(self.0) };
    }
}

pub struct Module {
    pub name: String,
    pub sha256: String,
    pub run: RunFn,
    // Drop library before deleting the private image (required on Windows).
    _library: Library,
    _image: Image,
}

#[cfg(target_os = "linux")]
mod platform {
    use super::*;
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    fn last_error() -> io::Error {
        let msg = unsafe { libc::dlerror() };
        if msg.is_null() {
            return invalid("dynamic loader failed");
        }
        invalid(&unsafe { CStr::from_ptr(msg) }.to_string_lossy())
    }
    pub fn open(path: &Path) -> io::Result<*mut c_void> {
        let name = CString::new(path.as_os_str().as_bytes())?;
        let handle = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            Err(last_error())
        } else {
            Ok(handle)
        }
    }
    pub fn symbol(handle: *mut c_void, name: &CStr) -> io::Result<*mut c_void> {
        let addr = unsafe { libc::dlsym(handle, name.as_ptr()) };
        if addr.is_null() {
            Err(last_error())
        } else {
            Ok(addr)
        }
    }
    pub unsafe fn close(handle: *mut c_void) {
        libc::dlclose(handle);
    }
}

#[cfg(windows)]
mod platform {
    use super::*;
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const i8) -> *mut c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
    }
    pub fn open(path: &Path) -> io::Result<*mut c_void> {
        let name: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        // Standalone modules may resolve system DLLs and dependencies in the
        // private image directory, never dependencies from the process cwd.
        let handle = unsafe { LoadLibraryExW(name.as_ptr(), std::ptr::null_mut(), 0x100 | 0x800) };
        if handle.is_null() {
            Err(io::Error::last_os_error())
        } else {
            Ok(handle)
        }
    }
    pub fn symbol(handle: *mut c_void, name: &CStr) -> io::Result<*mut c_void> {
        let addr = unsafe { GetProcAddress(handle, name.as_ptr()) };
        if addr.is_null() {
            Err(io::Error::last_os_error())
        } else {
            Ok(addr)
        }
    }
    pub unsafe fn close(handle: *mut c_void) {
        FreeLibrary(handle);
    }
}
