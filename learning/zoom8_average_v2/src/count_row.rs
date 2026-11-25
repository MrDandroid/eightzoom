//! Exact witnessed counters. Compact rows use one allocation and widen on demand.
use serde::{Deserialize, Serialize};
#[cfg(not(feature = "compact-average"))]
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CountRow {
    pub history: Vec<u8>,
    pub bucket: u8,
    pub counts: Vec<u64>,
}
#[cfg(feature = "compact-average")]
#[derive(Clone, Debug)]
pub(crate) struct CountRow(Box<[u8]>);

impl CountRow {
    pub fn new(history: &[u8], bucket: u8, counts: Vec<u64>) -> Self {
        #[cfg(not(feature = "compact-average"))]
        {
            Self {
                history: history.to_vec(),
                bucket,
                counts,
            }
        }
        #[cfg(feature = "compact-average")]
        {
            let max = counts.iter().copied().max().unwrap_or(0);
            let width = if max <= u8::MAX.into() {
                1
            } else if max <= u16::MAX.into() {
                2
            } else if max <= u32::MAX.into() {
                4
            } else {
                8
            };
            let mut bytes = Vec::with_capacity(10 + history.len() + counts.len() * width);
            bytes.extend_from_slice(&[bucket, width as u8]);
            bytes.extend_from_slice(
                &u32::try_from(history.len())
                    .expect("history exceeds u32")
                    .to_le_bytes(),
            );
            bytes.extend_from_slice(
                &u32::try_from(counts.len())
                    .expect("menu exceeds u32")
                    .to_le_bytes(),
            );
            bytes.extend_from_slice(history);
            for count in counts {
                bytes.extend_from_slice(&count.to_le_bytes()[..width]);
            }
            Self(bytes.into_boxed_slice())
        }
    }
    pub fn history(&self) -> &[u8] {
        #[cfg(not(feature = "compact-average"))]
        {
            &self.history
        }
        #[cfg(feature = "compact-average")]
        {
            &self.0[10..10 + self.history_len()]
        }
    }
    pub fn bucket(&self) -> u8 {
        #[cfg(not(feature = "compact-average"))]
        {
            self.bucket
        }
        #[cfg(feature = "compact-average")]
        {
            self.0[0]
        }
    }
    pub fn count_len(&self) -> usize {
        #[cfg(not(feature = "compact-average"))]
        {
            self.counts.len()
        }
        #[cfg(feature = "compact-average")]
        {
            u32::from_le_bytes(self.0[6..10].try_into().unwrap()) as usize
        }
    }
    pub fn count(&self, index: usize) -> u64 {
        assert!(index < self.count_len());
        #[cfg(not(feature = "compact-average"))]
        {
            self.counts[index]
        }
        #[cfg(feature = "compact-average")]
        {
            let width = self.0[1] as usize;
            let offset = 10 + self.history_len() + index * width;
            let mut bytes = [0; 8];
            bytes[..width].copy_from_slice(&self.0[offset..offset + width]);
            u64::from_le_bytes(bytes)
        }
    }
    pub fn counts(&self) -> impl ExactSizeIterator<Item = u64> + '_ {
        (0..self.count_len()).map(|i| self.count(i))
    }
    pub fn increment(&mut self, index: usize) -> Result<(), String> {
        let value = self.count(index).checked_add(1).ok_or("delta overflow")?;
        self.set_count(index, value);
        Ok(())
    }
    pub fn set_count(&mut self, index: usize, value: u64) {
        #[cfg(not(feature = "compact-average"))]
        {
            self.counts[index] = value;
        }
        #[cfg(feature = "compact-average")]
        {
            let width = self.0[1] as usize;
            if width < 8 && value >= (1u64 << (width * 8)) {
                let mut counts: Vec<_> = self.counts().collect();
                counts[index] = value;
                *self = Self::new(self.history(), self.bucket(), counts);
            } else {
                let offset = 10 + self.history_len() + index * width;
                self.0[offset..offset + width].copy_from_slice(&value.to_le_bytes()[..width]);
            }
        }
    }
    #[cfg(feature = "compact-average")]
    fn history_len(&self) -> usize {
        u32::from_le_bytes(self.0[2..6].try_into().unwrap()) as usize
    }
    #[cfg(feature = "compact-average")]
    pub fn packed(&self) -> &[u8] {
        &self.0
    }
    #[cfg(feature = "compact-average")]
    pub fn from_packed(bytes: Vec<u8>) -> Result<Self, String> {
        if bytes.len() < 10 || ![1, 2, 4, 8].contains(&bytes[1]) {
            return Err("invalid packed row header".into());
        }
        let h = u32::from_le_bytes(bytes[2..6].try_into().unwrap()) as u64;
        let n = u32::from_le_bytes(bytes[6..10].try_into().unwrap()) as u64;
        if 10 + h + n * bytes[1] as u64 != bytes.len() as u64 {
            return Err("invalid packed row length".into());
        }
        Ok(Self(bytes.into_boxed_slice()))
    }
}
#[cfg(feature = "compact-average")]
impl Serialize for CountRow {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut row = s.serialize_struct("CountRow", 3)?;
        row.serialize_field("history", self.history())?;
        row.serialize_field("bucket", &self.bucket())?;
        row.serialize_field("counts", &self.counts().collect::<Vec<_>>())?;
        row.end()
    }
}
#[cfg(feature = "compact-average")]
impl<'de> Deserialize<'de> for CountRow {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Legacy {
            history: Vec<u8>,
            bucket: u8,
            counts: Vec<u64>,
        }
        let row = Legacy::deserialize(d)?;
        Ok(Self::new(&row.history, row.bucket, row.counts))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn counters_widen_exactly_and_overflow_leaves_row_unchanged() {
        for boundary in [255, 65535, u32::MAX as u64, u64::MAX - 1] {
            let mut row = CountRow::new(&[3, 0, 255], 168, vec![boundary, 17]);
            row.increment(0).unwrap();
            assert_eq!(row.counts().collect::<Vec<_>>(), [boundary + 1, 17]);
            assert_eq!(row.history(), [3, 0, 255]);
            assert_eq!(row.bucket(), 168);
        }
        let mut row = CountRow::new(&[1], 3, vec![u64::MAX]);
        let before = serde_json::to_vec(&row).unwrap();
        assert!(row.increment(0).is_err());
        assert_eq!(serde_json::to_vec(&row).unwrap(), before);
    }
    #[test]
    fn exact_legacy_serialization_field_order_and_witness() {
        let row = CountRow::new(&[1, 0, 255], 168, vec![0, 256, u64::MAX]);
        assert_eq!(
            serde_json::to_string(&row).unwrap(),
            r#"{"history":[1,0,255],"bucket":168,"counts":[0,256,18446744073709551615]}"#
        );
    }
    #[cfg(feature = "compact-average")]
    #[test]
    fn packed_codec_roundtrips_long_paths_and_every_count_width() {
        let history: Vec<_> = (0..=255).cycle().take(10000).collect();
        for max in [255, 256, 65536, u64::MAX] {
            let row = CountRow::new(&history, 168, vec![0, max]);
            let restored = CountRow::from_packed(row.packed().to_vec()).unwrap();
            assert_eq!(restored.history(), history);
            assert_eq!(restored.counts().collect::<Vec<_>>(), [0, max]);
            let mut malformed = row.packed().to_vec();
            malformed[1] = 3;
            assert!(CountRow::from_packed(malformed).is_err());
            assert!(
                CountRow::from_packed(row.packed()[..row.packed().len() - 1].to_vec()).is_err()
            );
        }
    }
}
