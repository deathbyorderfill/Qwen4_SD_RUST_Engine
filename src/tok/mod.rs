//! Qwen byte-level BPE tokenizer from tokenizer.json (std only): NFC normalizer, the Qwen pre-tokenizer regex
//! hand-coded as a matcher, GPT-2 byte<->unicode map, rank-ordered BPE merges, literal added/special tokens.
#![allow(dead_code)]
mod unicode_tables;
use crate::json::Json;
use std::collections::HashMap;
use std::sync::Mutex;
use unicode_tables::*;

fn in_ranges(r: &[(u32, u32)], c: u32) -> bool {
    match r.binary_search_by(|&(a, b)| if c < a { std::cmp::Ordering::Greater } else if c > b { std::cmp::Ordering::Less } else { std::cmp::Ordering::Equal }) { Ok(_) => true, Err(_) => false }
}
#[inline] fn is_l(c: char) -> bool { if c.is_ascii() { c.is_ascii_alphabetic() } else { in_ranges(CAT_L, c as u32) } }
#[inline] fn is_m(c: char) -> bool { !c.is_ascii() && in_ranges(CAT_M, c as u32) }
#[inline] fn is_n(c: char) -> bool { if c.is_ascii() { c.is_ascii_digit() } else { in_ranges(CAT_N, c as u32) } }
#[inline] fn is_ws(c: char) -> bool { c.is_whitespace() }
#[inline] fn is_lm(c: char) -> bool { is_l(c) || is_m(c) }

// ---------------- NFC ----------------
fn ccc(c: u32) -> u8 { if c < 0x300 { return 0; } CCC.binary_search_by_key(&c, |&(a, _)| a).map(|i| CCC[i].1).unwrap_or(0) }
const SB: u32 = 0xAC00; const LB: u32 = 0x1100; const VB: u32 = 0x1161; const TB: u32 = 0x11A7;
const LC: u32 = 19; const VC: u32 = 21; const TC: u32 = 28; const NC: u32 = VC * TC; const SC: u32 = LC * NC;
fn decompose(c: u32, out: &mut Vec<u32>) {
    if (SB..SB + SC).contains(&c) {
        let s = c - SB;
        out.push(LB + s / NC); out.push(VB + (s % NC) / TC);
        if s % TC != 0 { out.push(TB + s % TC); }
        return;
    }
    if c >= 0xC0 {
        if let Ok(i) = DECOMP.binary_search_by_key(&c, |&(a, _)| a) { for &d in DECOMP[i].1 { decompose(d, out); } return; }
    }
    out.push(c);
}
fn compose_pair(a: u32, b: u32) -> Option<u32> {
    if (LB..LB + LC).contains(&a) && (VB..VB + VC).contains(&b) { return Some(SB + ((a - LB) * VC + (b - VB)) * TC); }
    if (SB..SB + SC).contains(&a) && (a - SB) % TC == 0 && (TB + 1..TB + TC).contains(&b) { return Some(a + (b - TB)); }
    COMPOSE.binary_search_by(|&(x, y, _)| (x, y).cmp(&(a, b))).ok().map(|i| COMPOSE[i].2)
}
pub fn nfc(s: &str) -> std::borrow::Cow<'_, str> {
    // fast path: nothing below U+00C0 decomposes or combines
    if s.chars().all(|c| (c as u32) < 0xC0) { return std::borrow::Cow::Borrowed(s); }
    let mut d: Vec<u32> = Vec::with_capacity(s.len());
    for c in s.chars() { decompose(c as u32, &mut d); }
    // canonical ordering
    let mut i = 0;
    while i < d.len() {
        if ccc(d[i]) == 0 { i += 1; continue; }
        let st = i; while i < d.len() && ccc(d[i]) != 0 { i += 1; }
        d[st..i].sort_by_key(|&c| ccc(c));
    }
    // canonical composition
    let mut out: Vec<u32> = Vec::with_capacity(d.len());
    let mut starter: Option<usize> = None; let mut last: Option<u8> = None;   // ccc of the last char after the starter
    for &c in &d {
        let cc = ccc(c);
        if let Some(si) = starter {
            let ok = match last { None => true, Some(l) => l != 0 && l < cc };
            if ok { if let Some(p) = compose_pair(out[si], c) { out[si] = p; continue; } }
        }
        if cc == 0 { starter = Some(out.len()); last = None; } else if starter.is_some() { last = Some(cc); }
        out.push(c);
    }
    std::borrow::Cow::Owned(out.into_iter().filter_map(char::from_u32).collect())
}

// ---------------- pre-tokenizer (Qwen regex) ----------------
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
fn is_punct(c: char) -> bool { !is_ws(c) && !is_l(c) && !is_m(c) && !is_n(c) }
fn match_at(ch: &[char], i: usize) -> usize {
    let n = ch.len(); let c = ch[i];
    // 1. contractions
    if c == '\'' && i + 1 < n {
        let l = |k: usize| if i + k < n { ch[i + k].to_ascii_lowercase() } else { '\0' };
        match l(1) { 's' | 't' | 'm' | 'd' => return 2, _ => {} }
        if (l(1) == 'r' && l(2) == 'e') || (l(1) == 'v' && l(2) == 'e') || (l(1) == 'l' && l(2) == 'l') { return 3; }
    }
    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    let lm_run = |mut j: usize| { while j < n && is_lm(ch[j]) { j += 1; } j };
    if c != '\r' && c != '\n' && !is_l(c) && !is_n(c) && i + 1 < n && is_lm(ch[i + 1]) { return lm_run(i + 1) - i; }
    if is_lm(c) { return lm_run(i) - i; }
    // 3. \p{N}
    if is_n(c) { return 1; }
    // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    let p_run = |mut j: usize| { while j < n && is_punct(ch[j]) { j += 1; } while j < n && (ch[j] == '\r' || ch[j] == '\n') { j += 1; } j };
    if c == ' ' && i + 1 < n && is_punct(ch[i + 1]) { return p_run(i + 1) - i; }
    if is_punct(c) { return p_run(i) - i; }
    // whitespace run
    let mut k = i; while k < n && is_ws(ch[k]) { k += 1; }
    // 5. \s*[\r\n]+
    if let Some(p) = (i..k).rev().find(|&p| ch[p] == '\r' || ch[p] == '\n') { return p + 1 - i; }
    // 6. \s+(?!\S)
    if k == n { return k - i; }
    if k - i >= 2 { return k - 1 - i; }
    // 7. \s+
    (k - i).max(1)
}
pub fn pretokenize(s: &str) -> Vec<String> {
    let ch: Vec<char> = s.chars().collect();
    let mut out = vec![]; let mut i = 0;
    while i < ch.len() { let l = match_at(&ch, i); out.push(ch[i..i + l].iter().collect()); i += l; }
    out
}

// ---------------- byte level ----------------
fn byte_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone(); let mut n = 0;
    for b in 0..256u32 { if !bs.contains(&b) { bs.push(b); cs.push(256 + n); n += 1; } }
    let mut t = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs.iter()) { t[*b as usize] = char::from_u32(*c).unwrap(); }
    t
}

fn b64_decode(s: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for &b in s.as_bytes() {
        let v = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\r' | b'\n' | b' ' => continue,
            _ => return Err(format!("bad base64 byte {b}")),
        };
        buf = (buf << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    Ok(out)
}

pub struct Tokenizer {
    pub vocab: HashMap<String, u32>,
    pub id_to_bytes: Vec<Vec<u8>>,
    merges: HashMap<(u32, u32), (u32, u32)>,   // HF BPE mode: pair -> (rank, merged id)
    ranks: HashMap<Vec<u8>, u32>,              // tiktoken BPE mode: raw token bytes -> rank/id
    tiktoken_mode: bool,
    byte_id: [u32; 256],
    added: Vec<(String, u32)>,                 // sorted by length desc for longest match
    pub special_ids: Vec<u32>,
    cache: Mutex<HashMap<String, Vec<u32>>>,
}

impl Tokenizer {
    /// Load tokenizer from a model directory (prefers Qwen4 `tiktoken.model` + `tokenizer_config.json`, falls back to `tokenizer.json`).
    pub fn load_from_dir(dir: &str) -> Result<Tokenizer, String> {
        let tt = crate::safetensors::resolve(std::path::Path::new(&format!("{dir}/tiktoken.model")));
        if tt.exists() {
            let cfg = crate::safetensors::resolve(std::path::Path::new(&format!("{dir}/tokenizer_config.json")));
            return Self::load_tiktoken(&tt, if cfg.exists() { Some(cfg.as_path()) } else { None });
        }
        let tj = crate::safetensors::resolve(std::path::Path::new(&format!("{dir}/tokenizer.json")));
        Self::load(&tj)
    }

    pub fn load_tiktoken(vocab_path: &std::path::Path, cfg_path: Option<&std::path::Path>) -> Result<Tokenizer, String> {
        let txt = std::fs::read_to_string(vocab_path).map_err(|e| format!("{}: {e}", vocab_path.display()))?;
        let mut ranks: HashMap<Vec<u8>, u32> = HashMap::with_capacity(260_000);
        let mut max_base = 0u32;
        for line in txt.lines() {
            if line.is_empty() { continue; }
            let mut it = line.split_whitespace();
            let b64 = it.next().ok_or("tiktoken line missing b64")?;
            let id: u32 = it.next().ok_or("tiktoken line missing rank")?.parse().map_err(|_| "bad rank")?;
            let raw = b64_decode(b64)?;
            max_base = max_base.max(id + 1);
            ranks.insert(raw, id);
        }
        let mut known_specials: HashMap<u32, String> = HashMap::new();
        if let Some(cp) = cfg_path {
            let ctxt = std::fs::read_to_string(cp).map_err(|e| format!("{}: {e}", cp.display()))?;
            let cj = Json::parse(&ctxt)?;
            if let Some(dec) = cj.get("added_tokens_decoder").and_then(|x| x.as_obj()) {
                for (k, v) in dec {
                    if let Ok(id) = k.parse::<u32>() {
                        if let Some(c) = v.get("content").and_then(|x| x.as_str()) {
                            known_specials.insert(id, c.to_string());
                        }
                    }
                }
            }
        }
        let final_vocab = max_base + 276;
        let mut added = Vec::with_capacity(276);
        let mut special_ids = Vec::with_capacity(276);
        for id in max_base..final_vocab {
            let content = known_specials.remove(&id).unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
            special_ids.push(id);
            added.push((content, id));
        }
        added.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let mut id_to_bytes = vec![Vec::new(); final_vocab as usize];
        let mut byte_id = [0u32; 256];
        for (raw, &id) in &ranks {
            if raw.len() == 1 { byte_id[raw[0] as usize] = id; }
            id_to_bytes[id as usize] = raw.clone();
        }
        for (c, id) in &added {
            id_to_bytes[*id as usize] = c.as_bytes().to_vec();
        }
        Ok(Tokenizer {
            vocab: HashMap::new(),
            id_to_bytes,
            merges: HashMap::new(),
            ranks,
            tiktoken_mode: true,
            byte_id,
            added,
            special_ids,
            cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn load(path: &std::path::Path) -> Result<Tokenizer, String> {
        let txt = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let j = Json::parse(&txt)?;
        let m = j.get("model").ok_or("no model")?;
        if m.get("type").and_then(|x| x.as_str()) != Some("BPE") { return Err("not a BPE model".into()); }
        let b2u = byte_to_unicode();
        let mut u2b: HashMap<char, u8> = HashMap::new();
        for (b, c) in b2u.iter().enumerate() { u2b.insert(*c, b as u8); }
        let mut vocab = HashMap::new(); let mut maxid = 0;
        for (k, v) in m.get("vocab").and_then(|x| x.as_obj()).ok_or("vocab")? {
            let id = v.as_i64().unwrap() as u32; vocab.insert(k.clone(), id); maxid = maxid.max(id);
        }
        let mut added = vec![]; let mut special_ids = vec![];
        for a in j.get("added_tokens").and_then(|x| x.as_arr()).unwrap_or(&[]) {
            let c = a.get("content").and_then(|x| x.as_str()).unwrap().to_string();
            let id = a.get("id").and_then(|x| x.as_i64()).unwrap() as u32;
            if a.get("special").and_then(|x| x.as_bool()) == Some(true) { special_ids.push(id); }
            maxid = maxid.max(id); added.push((c, id));
        }
        added.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        if added.iter().any(|(c, _)| !c.starts_with('<')) { return Err("added token not starting with '<' (encode() assumes it)".into()); }
        let mut id_to_bytes = vec![Vec::new(); maxid as usize + 1];
        for (k, &id) in &vocab { id_to_bytes[id as usize] = k.chars().map(|c| *u2b.get(&c).unwrap_or(&b'?')).collect(); }
        for (c, id) in &added { id_to_bytes[*id as usize] = c.as_bytes().to_vec(); }
        let mut byte_id = [0u32; 256];
        for b in 0..256 { byte_id[b] = *vocab.get(&b2u[b].to_string()).ok_or("byte not in vocab")?; }
        let mut merges = HashMap::new();
        for (rank, mm) in m.get("merges").and_then(|x| x.as_arr()).ok_or("merges")?.iter().enumerate() {
            let (a, b) = match mm {
                Json::Str(s) => { let mut it = s.splitn(2, ' '); (it.next().unwrap().to_string(), it.next().ok_or("bad merge")?.to_string()) }
                Json::Arr(v) => (v[0].as_str().unwrap().to_string(), v[1].as_str().unwrap().to_string()),
                _ => return Err("bad merge".into()),
            };
            let (ia, ib) = (vocab[&a], vocab[&b]);
            let im = *vocab.get(&format!("{a}{b}")).ok_or("merge result not in vocab")?;
            merges.entry((ia, ib)).or_insert((rank as u32, im));
        }
        Ok(Tokenizer { vocab, id_to_bytes, merges, ranks: HashMap::new(), tiktoken_mode: false, byte_id, added, special_ids, cache: Mutex::new(HashMap::new()) })
    }

    fn bpe_tiktoken(&self, piece: &[u8]) -> Vec<u32> {
        if let Some(&id) = self.ranks.get(piece) { return vec![id]; }
        if piece.len() <= 1 { return piece.iter().map(|&b| self.byte_id[b as usize]).collect(); }
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        let mut min_rank = (u32::MAX, usize::MAX);
        for i in 0..piece.len() - 1 {
            let r = self.ranks.get(&piece[i..i + 2]).copied().unwrap_or(u32::MAX);
            if r < min_rank.0 { min_rank = (r, i); }
            parts.push((i, r));
        }
        parts.push((piece.len() - 1, u32::MAX));
        parts.push((piece.len(), u32::MAX));
        let get_rank = |parts: &[(usize, u32)], i: usize| -> u32 {
            if i + 3 < parts.len() {
                self.ranks.get(&piece[parts[i].0..parts[i + 3].0]).copied().unwrap_or(u32::MAX)
            } else { u32::MAX }
        };
        while min_rank.0 != u32::MAX {
            let i = min_rank.1;
            if i > 0 { parts[i - 1].1 = get_rank(&parts, i - 1); }
            parts[i].1 = get_rank(&parts, i);
            parts.remove(i + 1);
            min_rank = (u32::MAX, usize::MAX);
            for (j, &(_, r)) in parts[..parts.len() - 1].iter().enumerate() {
                if r < min_rank.0 { min_rank = (r, j); }
            }
        }
        let mut out = Vec::with_capacity(parts.len() - 1);
        for i in 0..parts.len() - 1 {
            out.push(self.ranks[&piece[parts[i].0..parts[i + 1].0]]);
        }
        out
    }

    fn bpe(&self, piece: &str) -> Vec<u32> {
        if let Some(v) = self.cache.lock().unwrap().get(piece) { return v.clone(); }
        let w = if self.tiktoken_mode {
            self.bpe_tiktoken(piece.as_bytes())
        } else {
            let mut w: Vec<u32> = piece.bytes().map(|b| self.byte_id[b as usize]).collect();
            loop {
                let mut best: Option<(u32, usize, u32)> = None;
                for i in 0..w.len().saturating_sub(1) {
                    if let Some(&(r, m)) = self.merges.get(&(w[i], w[i + 1])) {
                        if best.map(|b| r < b.0).unwrap_or(true) { best = Some((r, i, m)); }
                    }
                }
                match best {
                    None => break,
                    Some((r, _, _)) => {
                        let mut o = Vec::with_capacity(w.len()); let mut i = 0;
                        while i < w.len() {
                            if i + 1 < w.len() { if let Some(&(r2, m2)) = self.merges.get(&(w[i], w[i + 1])) { if r2 == r { o.push(m2); i += 2; continue; } } }
                            o.push(w[i]); i += 1;
                        }
                        w = o;
                    }
                }
            }
            w
        };
        let mut c = self.cache.lock().unwrap();
        if c.len() > 200_000 { c.clear(); }
        c.insert(piece.to_string(), w.clone());
        w
    }

    fn encode_plain(&self, s: &str, out: &mut Vec<u32>) {
        if self.tiktoken_mode {
            for p in pretokenize(s) { out.extend(self.bpe(&p)); }
        } else {
            let s = nfc(s);
            for p in pretokenize(&s) { out.extend(self.bpe(&p)); }
        }
    }

    /// Encode text; added tokens (incl. specials) are matched literally first.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = vec![];
        let b = text.as_bytes();
        let (mut i, mut st) = (0usize, 0usize);
        while i < b.len() {
            if b[i] == b'<' {
                if let Some((c, id)) = self.added.iter().find(|(c, _)| b[i..].starts_with(c.as_bytes())) {
                    if st < i { self.encode_plain(&text[st..i], &mut out); }
                    out.push(*id); i += c.len(); st = i; continue;
                }
            }
            i += 1;
        }
        if st < b.len() { self.encode_plain(&text[st..], &mut out); }
        out
    }
    /// Encode a single segment with explicit control-token permission (matches encoding_qwen4.py).
    pub fn encode_segment(&self, text: &str, allow_special: bool, out: &mut Vec<u32>) {
        if text.is_empty() { return; }
        if allow_special { out.extend(self.encode(text)); } else { self.encode_plain(text, out); }
    }
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut v = vec![]; for &i in ids { if let Some(b) = self.id_to_bytes.get(i as usize) { v.extend_from_slice(b); } } v
    }
    pub fn decode(&self, ids: &[u32]) -> String { String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned() }
    pub fn id(&self, s: &str) -> Option<u32> { self.added.iter().find(|(c, _)| c == s).map(|x| x.1).or_else(|| self.vocab.get(s).copied()) }
}
