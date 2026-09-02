use std::fmt;

use super::{Cursor, Error, Result};

/// A metadata value, in the width the file declared it. Variant order is the
/// GGUF type id order, 0 through 12, which is what `Value::read` matches on.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

const ARRAY: u32 = 9;

impl Value {
    fn read(cur: &mut Cursor<'_>, ty: u32) -> Result<Self> {
        Ok(match ty {
            0 => Value::U8(cur.take(1)?[0]),
            1 => Value::I8(cur.take(1)?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(cur.take(2)?.try_into().unwrap())),
            3 => Value::I16(i16::from_le_bytes(cur.take(2)?.try_into().unwrap())),
            4 => Value::U32(cur.u32()?),
            5 => Value::I32(cur.u32()? as i32),
            6 => Value::F32(f32::from_bits(cur.u32()?)),
            7 => Value::Bool(cur.take(1)?[0] != 0),
            8 => Value::Str(read_str(cur)?),
            ARRAY => Value::Array(read_array(cur)?),
            10 => Value::U64(cur.u64()?),
            11 => Value::I64(cur.u64()? as i64),
            12 => Value::F64(f64::from_bits(cur.u64()?)),
            _ => return Err(Error::UnknownType(ty)),
        })
    }
}

/// u64 length then raw bytes. No NUL, and the length is file-controlled, so
/// `take` has to see it before anything is allocated.
pub(super) fn read_str(cur: &mut Cursor<'_>) -> Result<String> {
    let len = cur.u64()?;
    let bytes = cur.take(usize::try_from(len).unwrap_or(usize::MAX))?;
    String::from_utf8(bytes.to_vec()).map_err(|_| Error::NotUtf8)
}

fn read_array(cur: &mut Cursor<'_>) -> Result<Vec<Value>> {
    let elem = cur.u32()?;
    // Nesting is legal on paper and emitted by nobody. Allowing it would let the
    // file pick the recursion depth, and 12 bytes per level overflows the stack.
    if elem == ARRAY {
        return Err(Error::NestedArray);
    }
    let count = cur.u64()?;
    // Every element occupies at least one byte, so a count past the end of the
    // mapping is corrupt. Check it here or with_capacity turns it into a 2 GiB
    // allocation before the first read fails.
    let have = cur.remaining();
    if count > have as u64 {
        return Err(Error::Truncated {
            want: usize::try_from(count).unwrap_or(usize::MAX),
            have,
        });
    }
    let mut out = Vec::with_capacity(count as usize);
    for _ in 0..count {
        out.push(Value::read(cur, elem)?);
    }
    Ok(out)
}

/// The key-value block, kept in file order so a dump reproduces what a
/// llama.cpp loader prints. Lookups are a scan; there are a few dozen keys.
#[derive(Debug)]
pub struct Metadata {
    pairs: Vec<(String, Value)>,
}

impl Metadata {
    pub fn parse(cur: &mut Cursor<'_>, count: u64) -> Result<Self> {
        let mut pairs = Vec::new();
        for _ in 0..count {
            let key = read_str(cur)?;
            let ty = cur.u32()?;
            pairs.push((key, Value::read(cur, ty)?));
        }
        Ok(Self { pairs })
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn u32(&self, key: &str) -> Option<u32> {
        self.get(key)?.as_u32()
    }

    pub fn f32(&self, key: &str) -> Option<f32> {
        self.get(key)?.as_f32()
    }

    pub fn str(&self, key: &str) -> Option<&str> {
        self.get(key)?.as_str()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.pairs.iter().map(|(k, v)| (k.as_str(), v))
    }
}

impl Value {
    /// Converters disagree on the width of the same key, so take any integer
    /// that survives the narrowing rather than matching on one variant.
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Value::U8(v) => Some(u32::from(v)),
            Value::U16(v) => Some(u32::from(v)),
            Value::U32(v) => Some(v),
            Value::I8(v) => u32::try_from(v).ok(),
            Value::I16(v) => u32::try_from(v).ok(),
            Value::I32(v) => u32::try_from(v).ok(),
            Value::U64(v) => u32::try_from(v).ok(),
            Value::I64(v) => u32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Value::F32(v) => Some(v),
            Value::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(v) => Some(v),
            _ => None,
        }
    }
}

/// For dumps. Arrays print their length and a few elements; the token list is
/// 32000 strings and printing it in full is never what anyone wanted.
impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Str(s) => write!(f, "{s:?}"),
            Value::Array(v) => {
                write!(f, "[{} values]", v.len())?;
                v.iter().take(3).try_for_each(|e| write!(f, " {e}"))
            }
            scalar => write!(f, "{scalar:?}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gstr(s: &str) -> Vec<u8> {
        let mut v = (s.len() as u64).to_le_bytes().to_vec();
        v.extend_from_slice(s.as_bytes());
        v
    }

    fn kv(key: &str, ty: u32, payload: &[u8]) -> Vec<u8> {
        let mut v = gstr(key);
        v.extend_from_slice(&ty.to_le_bytes());
        v.extend_from_slice(payload);
        v
    }

    fn array(elem: u32, count: u64, body: &[u8]) -> Vec<u8> {
        let mut v = elem.to_le_bytes().to_vec();
        v.extend_from_slice(&count.to_le_bytes());
        v.extend_from_slice(body);
        v
    }

    fn parse(bytes: &[u8], count: u64) -> Result<Metadata> {
        Metadata::parse(&mut Cursor::new(bytes), count)
    }

    #[test]
    fn every_scalar_type_round_trips() {
        let cases: [(u32, Vec<u8>, Value); 12] = [
            (0, vec![7], Value::U8(7)),
            (1, vec![0xff], Value::I8(-1)),
            (2, 258u16.to_le_bytes().into(), Value::U16(258)),
            (3, (-2i16).to_le_bytes().into(), Value::I16(-2)),
            (4, 70000u32.to_le_bytes().into(), Value::U32(70000)),
            (5, (-3i32).to_le_bytes().into(), Value::I32(-3)),
            (6, 1.5f32.to_le_bytes().into(), Value::F32(1.5)),
            (7, vec![0], Value::Bool(false)),
            (8, gstr("llama"), Value::Str("llama".into())),
            (10, u64::MAX.to_le_bytes().into(), Value::U64(u64::MAX)),
            (11, (-4i64).to_le_bytes().into(), Value::I64(-4)),
            (12, (-0.25f64).to_le_bytes().into(), Value::F64(-0.25)),
        ];
        let bytes: Vec<u8> = cases
            .iter()
            .enumerate()
            .flat_map(|(i, (ty, payload, _))| kv(&format!("k{i}"), *ty, payload))
            .collect();

        let meta = parse(&bytes, cases.len() as u64).unwrap();
        for (i, (ty, _, want)) in cases.iter().enumerate() {
            assert_eq!(meta.get(&format!("k{i}")), Some(want), "type {ty}");
        }
        assert_eq!(meta.str("k8"), Some("llama"));
        assert_eq!(meta.f32("k6"), Some(1.5));
        assert_eq!(meta.u32("k0"), Some(7), "a u8 key should widen");
        assert_eq!(meta.u32("k10"), None, "u64::MAX does not fit a u32");
    }

    #[test]
    fn a_string_array_keeps_its_order() {
        let tokens = ["<unk>", "<s>", "</s>"];
        let body: Vec<u8> = tokens.iter().flat_map(|s| gstr(s)).collect();
        let bytes = kv("tokenizer.ggml.tokens", ARRAY, &array(8, 3, &body));

        let meta = parse(&bytes, 1).unwrap();
        let got = meta
            .get("tokenizer.ggml.tokens")
            .unwrap()
            .as_array()
            .unwrap();
        let got: Vec<&str> = got.iter().map(|v| v.as_str().unwrap()).collect();
        assert_eq!(got, tokens);
    }

    #[test]
    fn a_length_past_the_end_is_truncated() {
        // Each of these would ask for a terabyte before reading a byte.
        let huge = 1u64 << 40;
        let mut key_len = huge.to_le_bytes().to_vec();
        key_len.extend_from_slice(b"k");
        let cases = [
            key_len,
            kv("k", ARRAY, &array(8, huge, &[])),
            kv("k", ARRAY, &array(6, huge, &[])),
            kv("k", 8, &huge.to_le_bytes()),
        ];
        for (i, bytes) in cases.iter().enumerate() {
            let err = parse(bytes, 1).unwrap_err();
            assert!(matches!(err, Error::Truncated { .. }), "case {i}: {err:?}");
        }
    }

    #[test]
    fn a_short_array_stops_at_the_end_of_the_buffer() {
        // Count says four f32 but only three are there: still an error, and the
        // element size means the remaining-bytes check alone does not catch it.
        let body = [1.0f32, 2.0, 3.0].map(f32::to_le_bytes).concat();
        let bytes = kv("k", ARRAY, &array(6, 4, &body));
        assert!(matches!(
            parse(&bytes, 1).unwrap_err(),
            Error::Truncated { .. }
        ));
    }

    #[test]
    fn unreadable_values_are_named() {
        let nested = kv("k", ARRAY, &array(ARRAY, 1, &array(4, 0, &[])));
        assert!(matches!(parse(&nested, 1).unwrap_err(), Error::NestedArray));

        let unknown = kv("k", 13, &[0; 8]);
        assert!(matches!(
            parse(&unknown, 1).unwrap_err(),
            Error::UnknownType(13)
        ));

        let bad_utf8 = {
            let mut v = gstr("k");
            v.extend_from_slice(&8u32.to_le_bytes());
            v.extend_from_slice(&1u64.to_le_bytes());
            v.push(0xff);
            v
        };
        assert!(matches!(parse(&bad_utf8, 1).unwrap_err(), Error::NotUtf8));
    }
}
