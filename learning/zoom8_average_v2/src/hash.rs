use serde::Serialize;
use std::io::{self, BufWriter, Write};

/// Serialize directly into a buffered digest sink; canonical serde field/map order
/// must match the payload written to disk.
pub(crate) struct HashWriter(ring::digest::Context);
impl HashWriter {
    pub fn new() -> Self {
        Self(ring::digest::Context::new(&ring::digest::SHA256))
    }
    pub fn update(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }
    pub fn json(&mut self, value: &impl Serialize) -> io::Result<()> {
        let mut buffer = BufWriter::new(self);
        serde_json::to_writer(&mut buffer, value)?;
        buffer.flush()
    }
    pub fn finish(self) -> String {
        self.0
            .finish()
            .as_ref()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }
}
impl Write for HashWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.update(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
