//! Minimal reader and writer for NumPy `.npy` and `.npz` files.
//!
//! Only what the command line needs: C-ordered numeric arrays, little-endian or
//! single-byte types, read into `f64` or `i64`. Object arrays (pickles) are refused.

use std::io::{Read, Seek, Write};
use std::path::Path;

use crate::error::{bail, Error, Result};

const MAGIC: &[u8] = b"\x93NUMPY";

#[derive(Debug, Clone, PartialEq)]
pub struct Array {
    pub shape: Vec<usize>,
    pub data: Data,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Data {
    F64(Vec<f64>),
    I64(Vec<i64>),
}

impl Array {
    pub fn len(&self) -> usize {
        self.shape.first().copied().unwrap_or(1)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_f64(&self) -> Vec<f64> {
        match &self.data {
            Data::F64(v) => v.clone(),
            Data::I64(v) => v.iter().map(|&x| x as f64).collect(),
        }
    }

    /// Integer labels: a 1-D integer array, or the argmax of each row of a 2-D array.
    pub fn class_labels(&self, k: usize) -> Result<Vec<i64>> {
        if self.shape.len() == 2 && self.shape[1] != k {
            bail!("expected {k} probability columns");
        }
        self.labels()
    }

    pub fn labels(&self) -> Result<Vec<i64>> {
        match (self.shape.len(), &self.data) {
            (1, Data::I64(v)) => Ok(v.clone()),
            (1, Data::F64(v)) => v
                .iter()
                .map(|&x| {
                    if x.fract() == 0.0 && x.is_finite() {
                        Ok(x as i64)
                    } else {
                        bail!("expected integer labels, found {x}")
                    }
                })
                .collect(),
            (2, _) => {
                let k = self.shape[1];
                let v = self.as_f64();
                crate::watermark::validate_probs(&v, k)?;
                Ok(v.chunks(k)
                    .map(|r| crate::watermark::argmax(r) as i64)
                    .collect())
            }
            _ => bail!(
                "expected labels (N,) or probabilities (N, K), got shape {:?}",
                self.shape
            ),
        }
    }

    pub fn f64(shape: Vec<usize>, data: Vec<f64>) -> Self {
        Array {
            shape,
            data: Data::F64(data),
        }
    }

    pub fn i64(shape: Vec<usize>, data: Vec<i64>) -> Self {
        Array {
            shape,
            data: Data::I64(data),
        }
    }
}

fn header_value<'a>(header: &'a str, key: &str) -> Result<&'a str> {
    let pat = format!("'{key}':");
    let start = header
        .find(&pat)
        .ok_or_else(|| Error::new(format!("npy header has no {key}")))?
        + pat.len();
    Ok(header[start..].trim_start())
}

fn parse_shape(rest: &str) -> Result<Vec<usize>> {
    let open = rest
        .find('(')
        .ok_or_else(|| Error::new("bad shape in npy header"))?;
    let close = rest
        .find(')')
        .ok_or_else(|| Error::new("bad shape in npy header"))?;
    rest[open + 1..close]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<usize>()
                .map_err(|_| Error::new(format!("bad dimension {s:?}")))
        })
        .collect()
}

/// Read one `.npy` stream.
pub fn read_npy(mut r: impl Read) -> Result<Array> {
    let mut magic = [0u8; 8];
    if r.read_exact(&mut magic).is_err() || &magic[..6] != MAGIC {
        bail!("not a .npy file");
    }
    let hlen = match magic[6] {
        1 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)
                .map_err(|_| Error::new("truncated .npy header"))?;
            u16::from_le_bytes(b) as usize
        }
        2 | 3 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)
                .map_err(|_| Error::new("truncated .npy header"))?;
            u32::from_le_bytes(b) as usize
        }
        v => bail!("unsupported .npy version {v}"),
    };
    let mut h = vec![0u8; hlen];
    r.read_exact(&mut h)
        .map_err(|_| Error::new("truncated .npy header"))?;
    let header = String::from_utf8_lossy(&h).to_string();
    let descr = header_value(&header, "descr")?;
    let descr = descr.trim_start_matches(['\'', '"']);
    let descr: String = descr
        .chars()
        .take_while(|c| *c != '\'' && *c != '"')
        .collect();
    if header_value(&header, "fortran_order")?.starts_with("True") {
        bail!("Fortran-ordered arrays are not supported; save with np.ascontiguousarray");
    }
    let shape = parse_shape(header_value(&header, "shape")?)?;
    let n: usize = shape.iter().product();
    let (endian, kind) = descr.split_at(1);
    if endian == ">" {
        bail!("big-endian arrays are not supported ({descr})");
    }
    let mut raw = Vec::new();
    r.read_to_end(&mut raw)?;
    macro_rules! conv {
        ($t:ty, $size:expr, $variant:ident, $cast:ty) => {{
            if raw.len() < n * $size {
                bail!("truncated .npy data");
            }
            Data::$variant(
                raw[..n * $size]
                    .chunks_exact($size)
                    .map(|c| <$t>::from_le_bytes(c.try_into().unwrap()) as $cast)
                    .collect(),
            )
        }};
    }
    let data = match kind {
        "f8" => conv!(f64, 8, F64, f64),
        "f4" => conv!(f32, 4, F64, f64),
        "i8" => conv!(i64, 8, I64, i64),
        "i4" => conv!(i32, 4, I64, i64),
        "i2" => conv!(i16, 2, I64, i64),
        "i1" => conv!(i8, 1, I64, i64),
        "u8" => conv!(u64, 8, I64, i64),
        "u4" => conv!(u32, 4, I64, i64),
        "u2" => conv!(u16, 2, I64, i64),
        "u1" => conv!(u8, 1, I64, i64),
        "b1" => conv!(u8, 1, I64, i64),
        _ => bail!("unsupported dtype {descr:?}"),
    };
    Ok(Array { shape, data })
}

/// Write one `.npy` stream (version 1.0, `<f8` or `<i8`).
pub fn write_npy(mut w: impl Write, a: &Array) -> Result<()> {
    let descr = match a.data {
        Data::F64(_) => "<f8",
        Data::I64(_) => "<i8",
    };
    let shape = match a.shape.len() {
        1 => format!("({},)", a.shape[0]),
        _ => format!(
            "({})",
            a.shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    let total = MAGIC.len() + 2 + 2 + header.len() + 1;
    header.push_str(&" ".repeat((64 - total % 64) % 64));
    header.push('\n');
    w.write_all(MAGIC)?;
    w.write_all(&[1, 0])?;
    w.write_all(&(header.len() as u16).to_le_bytes())?;
    w.write_all(header.as_bytes())?;
    match &a.data {
        Data::F64(v) => v.iter().try_for_each(|x| w.write_all(&x.to_le_bytes()))?,
        Data::I64(v) => v.iter().try_for_each(|x| w.write_all(&x.to_le_bytes()))?,
    }
    Ok(())
}

pub fn load_npy(path: &Path) -> Result<Array> {
    let f =
        std::fs::File::open(path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
    read_npy(std::io::BufReader::new(f)).map_err(|e| Error::new(format!("{}: {e}", path.display())))
}

pub fn save_npy(path: &Path, a: &Array) -> Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    write_npy(&mut f, a)?;
    f.flush()?;
    Ok(())
}

/// Read named arrays from an `.npz` archive.
pub fn load_npz(path: &Path, names: &[&str]) -> Result<Vec<Array>> {
    let f =
        std::fs::File::open(path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
    read_npz(f, names).map_err(|e| Error::new(format!("{}: {e}", path.display())))
}

/// Read named arrays from an `.npz` archive held in memory.
pub fn read_npz<R: Read + Seek>(r: R, names: &[&str]) -> Result<Vec<Array>> {
    let mut z = zip::ZipArchive::new(r).map_err(|e| Error::new(e.to_string()))?;
    names
        .iter()
        .map(|n| {
            let entry = z
                .by_name(&format!("{n}.npy"))
                .map_err(|_| Error::new(format!("no array named {n:?}")))?;
            read_npy(entry)
        })
        .collect()
}

/// One array as `.npy` bytes.
pub fn npy_bytes(a: &Array) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    write_npy(&mut v, a)?;
    Ok(v)
}

/// Named arrays as `.npz` bytes.
pub fn npz_bytes(arrays: &[(&str, &Array)]) -> Result<Vec<u8>> {
    let mut c = std::io::Cursor::new(Vec::new());
    save_npz_to(&mut c, arrays)?;
    Ok(c.into_inner())
}

pub fn save_npz(path: &Path, arrays: &[(&str, &Array)]) -> Result<()> {
    save_npz_to(std::fs::File::create(path)?, arrays)
}

fn save_npz_to<W: Write + Seek>(w: W, arrays: &[(&str, &Array)]) -> Result<()> {
    let mut z = zip::ZipWriter::new(w);
    let opts = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    for (name, a) in arrays {
        z.start_file(format!("{name}.npy"), opts)
            .map_err(|e| Error::new(e.to_string()))?;
        write_npy(&mut z, a)?;
    }
    z.finish().map_err(|e| Error::new(e.to_string()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npy_round_trip() {
        for a in [
            Array::f64(vec![2, 3], vec![0.0, 0.5, 1.0, -2.0, 3.25, 1e-9]),
            Array::i64(vec![4], vec![1, -2, 3, 9]),
        ] {
            let mut buf = Vec::new();
            write_npy(&mut buf, &a).unwrap();
            assert_eq!((buf.len() - a.shape.iter().product::<usize>() * 8) % 64, 0);
            assert_eq!(read_npy(&buf[..]).unwrap(), a);
        }
    }

    #[test]
    fn npz_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("t.npz");
        let a = Array::f64(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let b = Array::i64(vec![2], vec![7, 8]);
        save_npz(&p, &[("a", &a), ("b", &b)]).unwrap();
        let got = load_npz(&p, &["b", "a"]).unwrap();
        assert_eq!(got, vec![b, a]);
        assert!(load_npz(&p, &["missing"]).is_err());
    }

    #[test]
    fn labels_from_probabilities() {
        let a = Array::f64(vec![2, 3], vec![0.1, 0.7, 0.2, 0.5, 0.2, 0.3]);
        assert_eq!(a.labels().unwrap(), vec![1, 0]);
        assert!(a.class_labels(4).is_err());
        assert!(Array::f64(vec![2], vec![0.5, 1.0]).labels().is_err());
    }

    #[test]
    fn refuses_object_arrays() {
        let mut buf = Vec::new();
        let header = "{'descr': '|O', 'fortran_order': False, 'shape': (1,), }\n";
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&[1, 0]);
        buf.extend_from_slice(&(header.len() as u16).to_le_bytes());
        buf.extend_from_slice(header.as_bytes());
        buf.extend_from_slice(&[0; 8]);
        assert!(read_npy(&buf[..]).is_err());
    }
}
