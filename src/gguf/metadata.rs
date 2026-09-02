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
fn read_str(cur: &mut Cursor<'_>) -> Result<String> {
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
