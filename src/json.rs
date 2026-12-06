//! Small JSON parser/serializer (std only). Objects keep insertion order.
#![allow(dead_code)]
use std::fmt::Write;

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Int(i64),   // a number written without '.', 'e' or 'E' (Python json keeps ints and floats apart)
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn get(&self, k: &str) -> Option<&Json> {
        match self { Json::Obj(v) => v.iter().find(|(a, _)| a == k).map(|(_, b)| b), _ => None }
    }
    pub fn as_str(&self) -> Option<&str> { if let Json::Str(s) = self { Some(s) } else { None } }
    pub fn as_f64(&self) -> Option<f64> { match self { Json::Num(n) => Some(*n), Json::Int(i) => Some(*i as f64), _ => None } }
    pub fn as_i64(&self) -> Option<i64> { match self { Json::Int(i) => Some(*i), Json::Num(n) => Some(*n as i64), _ => None } }
    pub fn as_bool(&self) -> Option<bool> { if let Json::Bool(b) = self { Some(*b) } else { None } }
    pub fn as_arr(&self) -> Option<&[Json]> { if let Json::Arr(v) = self { Some(v) } else { None } }
    pub fn as_obj(&self) -> Option<&[(String, Json)]> { if let Json::Obj(v) = self { Some(v) } else { None } }

    pub fn parse(s: &str) -> Result<Json, String> {
        let mut p = P { b: s.as_bytes(), i: 0 };
        p.ws();
        let v = p.value()?;
        p.ws();
        if p.i != p.b.len() { return Err(format!("trailing data at {}", p.i)); }
        Ok(v)
    }

    pub fn dump(&self) -> String { let mut s = String::new(); self.write(&mut s); s }
    pub fn write(&self, o: &mut String) {
        match self {
            Json::Null => o.push_str("null"),
            Json::Bool(b) => o.push_str(if *b { "true" } else { "false" }),
            Json::Int(i) => { let _ = write!(o, "{}", i); }
            Json::Num(n) => {
                if n.fract() == 0.0 && n.abs() < 1e15 { let _ = write!(o, "{}", *n as i64); } else { let _ = write!(o, "{}", n); }
            }
            Json::Str(s) => write_str(o, s),
            Json::Arr(v) => {
                o.push('[');
                for (i, x) in v.iter().enumerate() { if i > 0 { o.push(','); } x.write(o); }
                o.push(']');
            }
            Json::Obj(v) => {
                o.push('{');
                for (i, (k, x)) in v.iter().enumerate() { if i > 0 { o.push(','); } write_str(o, k); o.push(':'); x.write(o); }
                o.push('}');
            }
        }
    }
}

/// Python `repr(float)` (json.dumps uses it): shortest round-trip digits, fixed notation for 1e-4 <= |x| < 1e16.
pub fn py_float(x: f64) -> String {
    if x.is_nan() { return "NaN".into(); }
    if x.is_infinite() { return if x > 0.0 { "Infinity".into() } else { "-Infinity".into() }; }
    if x == 0.0 { return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() }; }
    let e = format!("{:e}", x);                 // e.g. -1.2345e-7
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let neg = mant.starts_with('-');
    let digits: String = mant.chars().filter(|c| c.is_ascii_digit()).collect();
    let sign = if neg { "-" } else { "" };
    if (-4..16).contains(&exp) {
        let n = digits.len() as i32;
        let body = if exp >= 0 {
            if n <= exp + 1 { format!("{}{}.0", digits, "0".repeat((exp + 1 - n) as usize)) }
            else { format!("{}.{}", &digits[..(exp + 1) as usize], &digits[(exp + 1) as usize..]) }
        } else { format!("0.{}{}", "0".repeat((-exp - 1) as usize), digits) };
        format!("{sign}{body}")
    } else {
        let m = if digits.len() > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits.clone() };
        format!("{sign}{m}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    }
}

/// Python `json.dumps(x, ensure_ascii=False)` (separators ", " and ": ", key order kept).
pub fn py_dumps(j: &Json) -> String { let mut o = String::new(); py_write(j, &mut o); o }
fn py_write(j: &Json, o: &mut String) {
    match j {
        Json::Null => o.push_str("null"),
        Json::Bool(b) => o.push_str(if *b { "true" } else { "false" }),
        Json::Int(i) => { let _ = write!(o, "{}", i); }
        Json::Num(n) => o.push_str(&py_float(*n)),
        Json::Str(s) => write_str(o, s),
        Json::Arr(v) => { o.push('['); for (i, x) in v.iter().enumerate() { if i > 0 { o.push_str(", "); } py_write(x, o); } o.push(']'); }
        Json::Obj(v) => { o.push('{'); for (i, (k, x)) in v.iter().enumerate() { if i > 0 { o.push_str(", "); } write_str(o, k); o.push_str(": "); py_write(x, o); } o.push('}'); }
    }
}

pub fn write_str(o: &mut String, s: &str) {
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            '\u{8}' => o.push_str("\\b"),
            '\u{c}' => o.push_str("\\f"),
            c if (c as u32) < 0x20 => { let _ = write!(o, "\\u{:04x}", c as u32); }
            c => o.push(c),
        }
    }
    o.push('"');
}

struct P<'a> { b: &'a [u8], i: usize }
impl<'a> P<'a> {
    fn ws(&mut self) { while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\n' | b'\r' | b'\t') { self.i += 1; } }
    fn err<T>(&self, m: &str) -> Result<T, String> { Err(format!("json: {m} at byte {}", self.i)) }
    fn value(&mut self) -> Result<Json, String> {
        if self.i >= self.b.len() { return self.err("eof"); }
        match self.b[self.i] {
            b'{' => {
                self.i += 1; let mut v = Vec::new(); self.ws();
                if self.peek() == Some(b'}') { self.i += 1; return Ok(Json::Obj(v)); }
                loop {
                    self.ws();
                    if self.peek() != Some(b'"') { return self.err("expected key"); }
                    let k = self.string()?; self.ws();
                    if self.peek() != Some(b':') { return self.err("expected :"); }
                    self.i += 1; self.ws();
                    let x = self.value()?; v.push((k, x)); self.ws();
                    match self.peek() { Some(b',') => self.i += 1, Some(b'}') => { self.i += 1; return Ok(Json::Obj(v)); } _ => return self.err("expected , or }") }
                }
            }
            b'[' => {
                self.i += 1; let mut v = Vec::new(); self.ws();
                if self.peek() == Some(b']') { self.i += 1; return Ok(Json::Arr(v)); }
                loop {
                    self.ws(); v.push(self.value()?); self.ws();
                    match self.peek() { Some(b',') => self.i += 1, Some(b']') => { self.i += 1; return Ok(Json::Arr(v)); } _ => return self.err("expected , or ]") }
                }
            }
            b'"' => Ok(Json::Str(self.string()?)),
            b't' => self.lit("true", Json::Bool(true)),
            b'f' => self.lit("false", Json::Bool(false)),
            b'n' => self.lit("null", Json::Null),
            _ => self.number(),
        }
    }
    fn peek(&self) -> Option<u8> { self.b.get(self.i).copied() }
    fn lit(&mut self, s: &str, v: Json) -> Result<Json, String> {
        if self.b[self.i..].starts_with(s.as_bytes()) { self.i += s.len(); Ok(v) } else { self.err("bad literal") }
    }
    fn number(&mut self) -> Result<Json, String> {
        let st = self.i;
        while self.i < self.b.len() && matches!(self.b[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') { self.i += 1; }
        let t = std::str::from_utf8(&self.b[st..self.i]).unwrap();
        if !t.contains(['.', 'e', 'E']) { if let Ok(i) = t.parse::<i64>() { return Ok(Json::Int(i)); } }
        t.parse::<f64>().map(Json::Num).or_else(|_| self.err("bad number"))
    }
    fn hex4(&mut self) -> Result<u32, String> {
        if self.i + 4 > self.b.len() { return self.err("short \\u"); }
        let t = std::str::from_utf8(&self.b[self.i..self.i + 4]).map_err(|_| "utf8".to_string())?;
        self.i += 4;
        u32::from_str_radix(t, 16).or_else(|_| self.err("bad \\u"))
    }
    fn string(&mut self) -> Result<String, String> {
        self.i += 1; // opening quote
        let mut out: Vec<u8> = Vec::new();
        loop {
            let st = self.i;
            while self.i < self.b.len() && self.b[self.i] != b'"' && self.b[self.i] != b'\\' { self.i += 1; }
            out.extend_from_slice(&self.b[st..self.i]);
            if self.i >= self.b.len() { return self.err("unterminated string"); }
            if self.b[self.i] == b'"' { self.i += 1; break; }
            self.i += 1;
            let c = match self.peek() { Some(c) => c, None => return self.err("bad escape") };
            self.i += 1;
            match c {
                b'"' => out.push(b'"'), b'\\' => out.push(b'\\'), b'/' => out.push(b'/'),
                b'b' => out.push(8), b'f' => out.push(12), b'n' => out.push(b'\n'), b'r' => out.push(b'\r'), b't' => out.push(b'\t'),
                b'u' => {
                    let mut cp = self.hex4()?;
                    if (0xD800..0xDC00).contains(&cp) && self.b[self.i..].starts_with(b"\\u") {
                        self.i += 2;
                        let lo = self.hex4()?;
                        if (0xDC00..0xE000).contains(&lo) { cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); }
                        else { let mut t = [0u8; 4]; out.extend_from_slice('\u{FFFD}'.encode_utf8(&mut t).as_bytes()); cp = lo; }
                    }
                    let ch = char::from_u32(cp).unwrap_or('\u{FFFD}');
                    let mut t = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut t).as_bytes());
                }
                _ => return self.err("bad escape"),
            }
        }
        String::from_utf8(out).or_else(|_| self.err("invalid utf8 in string"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        let s = r#"{"a":[1,2.5,-3e2,true,null],"b":"x\"yé😀\n","c":{}}"#;
        let j = Json::parse(s).unwrap();
        assert_eq!(j.get("b").unwrap().as_str().unwrap(), "x\"yé😀\n");
        assert_eq!(j.get("a").unwrap().as_arr().unwrap()[2].as_f64().unwrap(), -300.0);
        let j2 = Json::parse(&j.dump()).unwrap();
        assert_eq!(j, j2);
    }
}
