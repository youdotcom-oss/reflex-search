//! Safetensors header index and typed readers (`BF16`, `F16`, `F32`, and row-scaled `I8`).

use crate::s1_engine::simd::{Packed, bf16_to_f32};
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::collections::HashMap;

struct Entry {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

/// IEEE 754 binary16 -> f32 conversion (handles subnormals, infinities, and NaNs).
#[inline(always)]
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = (mant as f32) * (1.0 / 16_777_216.0);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        let f_bits = sign | 0x7f80_0000 | (mant << 13);
        return f32::from_bits(f_bits);
    }
    let f_bits = sign | ((exp + 112) << 23) | (mant << 13);
    f32::from_bits(f_bits)
}

/// Round f32 -> bf16 ties-to-even.
#[inline(always)]
fn f32_to_bf16_bits(x: f32) -> u16 {
    let u = x.to_bits();
    if x.is_nan() {
        return ((u >> 16) as u16) | 0x0040;
    }
    let lsb = (u >> 16) & 1;
    (u.wrapping_add(0x7fff + lsb) >> 16) as u16
}

pub(crate) struct Tensors<'a> {
    buf: &'a [u8],
    header_len: usize,
    index: HashMap<String, Entry>,
}

fn dtype_size(dtype: &str) -> Option<usize> {
    match dtype {
        "BOOL" | "U8" | "I8" => Some(1),
        "BF16" | "F16" | "U16" | "I16" => Some(2),
        "F32" | "U32" | "I32" => Some(4),
        "F64" | "U64" | "I64" => Some(8),
        _ => None,
    }
}

impl<'a> Tensors<'a> {
    pub(crate) fn parse(buf: &'a [u8]) -> Result<Self> {
        ensure!(buf.len() >= 8, "not a safetensors file");
        let n = u64::from_le_bytes(buf[..8].try_into()?) as usize;
        let header_len = 8usize
            .checked_add(n)
            .filter(|&h| h <= buf.len())
            .context("truncated safetensors header")?;
        let header: Value = serde_json::from_slice(&buf[8..header_len])?;
        let mut index = HashMap::new();
        for (name, v) in header.as_object().context("safetensors header")? {
            if name == "__metadata__" {
                continue;
            }
            let dtype = v["dtype"]
                .as_str()
                .with_context(|| format!("{name}: dtype"))?
                .to_string();
            let shape = v["shape"]
                .as_array()
                .with_context(|| format!("{name}: shape"))?
                .iter()
                .map(|x| {
                    x.as_u64()
                        .map(|x| x as usize)
                        .with_context(|| format!("{name}: shape"))
                })
                .collect::<Result<Vec<_>>>()?;
            let off = v["data_offsets"]
                .as_array()
                .filter(|o| o.len() == 2)
                .with_context(|| format!("{name}: data_offsets"))?;
            let at = |i: usize| {
                off[i]
                    .as_u64()
                    .and_then(|x| usize::try_from(x).ok()?.checked_add(header_len))
                    .with_context(|| format!("{name}: data_offsets"))
            };
            let (start, end) = (at(0)?, at(1)?);
            let bytes = |s: usize| shape.iter().try_fold(s, |n, &d| n.checked_mul(d));
            let size_ok = dtype_size(&dtype)
                .is_none_or(|s| bytes(s).is_some_and(|b| Some(b) == end.checked_sub(start)));
            ensure!(
                start <= end && end <= buf.len() && size_ok,
                "{name}: bad data offsets"
            );
            index.insert(
                name.clone(),
                Entry {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }
        Ok(Self {
            buf,
            header_len,
            index,
        })
    }

    pub(crate) fn header(&self) -> &'a [u8] {
        &self.buf[..self.header_len]
    }

    pub(crate) fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    fn entry_any_16(&self, name: &str, shape: &[usize]) -> Result<(&Entry, bool)> {
        let e = self
            .index
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        let is_f16 = match e.dtype.as_str() {
            "BF16" => false,
            "F16" => true,
            other => bail!("{name}: expected BF16 or F16, got {other}"),
        };
        if e.shape != shape {
            bail!("{name}: expected shape {shape:?}, got {:?}", e.shape);
        }
        Ok((e, is_f16))
    }

    fn entry_exact(&self, name: &str, dtype: &str, shape: &[usize]) -> Result<&Entry> {
        let e = self
            .index
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        if e.dtype != dtype {
            bail!("{name}: expected {dtype}, got {}", e.dtype);
        }
        if e.shape != shape {
            bail!("{name}: expected shape {shape:?}, got {:?}", e.shape);
        }
        Ok(e)
    }

    pub(crate) fn embed_offset_and_f16(
        &self,
        name: &str,
        shape: &[usize],
    ) -> Result<(usize, bool)> {
        let (e, is_f16) = self.entry_any_16(name, shape)?;
        Ok((e.start, is_f16))
    }

    pub(crate) fn bf16(&self, name: &str, shape: &[usize]) -> Result<Vec<u16>> {
        let (e, is_f16) = self.entry_any_16(name, shape)?;
        let raw = &self.buf[e.start..e.end];
        if !is_f16 {
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| u16::from_le_bytes(b))
                .collect())
        } else {
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f32_to_bf16_bits(f16_to_f32(u16::from_le_bytes(b))))
                .collect())
        }
    }

    pub(crate) fn bf16_f32(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let (e, is_f16) = self.entry_any_16(name, shape)?;
        let raw = &self.buf[e.start..e.end];
        if !is_f16 {
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16_to_f32(u16::from_le_bytes(b)))
                .collect())
        } else {
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16_to_f32(u16::from_le_bytes(b)))
                .collect())
        }
    }

    pub(crate) fn f32(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let e = self.entry_exact(name, "F32", shape)?;
        Ok(self.buf[e.start..e.end]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect())
    }

    pub(crate) fn packed(&self, name: &str, n: usize, k: usize) -> Result<Packed> {
        self.packed_slices(name, 1, n, k)?
            .pop()
            .context("missing matrix")
    }

    pub(crate) fn packed_slices(
        &self,
        name: &str,
        slices: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<Packed>> {
        if self.index.get(name).is_some_and(|e| e.dtype == "I8") {
            let rows = slices * n;
            let e = self.entry_exact(name, "I8", &[rows, k])?;
            let scales = self.f32(&format!("{name}.scale"), &[rows])?;
            ensure!(
                scales.iter().all(|s| s.is_finite() && *s > 0.),
                "{name}: invalid INT8 scale"
            );
            return Ok(self.buf[e.start..e.end]
                .chunks_exact(n * k)
                .zip(scales.chunks_exact(n))
                .map(|(codes, scale)| Packed::from_int8(codes, scale, k))
                .collect());
        }
        let (e, is_f16) = self.entry_any_16(name, &[slices * n, k])?;
        let raw = &self.buf[e.start..e.end];
        let chunk_bytes = n * k * 2;
        if !is_f16 {
            Ok(raw
                .chunks_exact(chunk_bytes)
                .map(|b| Packed::from_le_bytes(b, n, k))
                .collect())
        } else {
            Ok(raw
                .chunks_exact(chunk_bytes)
                .map(|b| {
                    let mut bf_bytes = Vec::with_capacity(chunk_bytes);
                    for &pair in b.as_chunks::<2>().0 {
                        let bf = f32_to_bf16_bits(f16_to_f32(u16::from_le_bytes(pair)));
                        bf_bytes.extend_from_slice(&bf.to_le_bytes());
                    }
                    Packed::from_le_bytes(&bf_bytes, n, k)
                })
                .collect())
        }
    }
}
