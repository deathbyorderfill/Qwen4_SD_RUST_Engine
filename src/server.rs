//! OpenAI-compatible HTTP/1.1 server (std only): /v1/models, /v1/chat/completions (non-stream + SSE).
//! Thread per connection, keep-alive. The model sits behind the `Engine` trait (a stub echo engine until F1 lands).
#![allow(dead_code)]
use crate::chat::{self, ChatOpts};
use crate::json::Json;
use crate::tok::Tokenizer;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Clone)]
pub struct GenRequest { pub prompt: Vec<u32>, pub max_tokens: usize, pub temperature: f32, pub stop_ids: Vec<u32>, pub top_p: f32, pub top_k: usize, pub seed: Option<u64>,
                       /// `</think>` id when generation starts inside a thinking block (enables the repetition guard there).
                       pub think_end: Option<u32>,
                       /// Prefix-cache namespace (hash of the request's `cache_salt`, 0 = none): requests only share cached
                       /// prefixes with requests of the same salt.
                       pub salt: u64 }
/// Exact scoring result of a prompt: per prompt position i >= 1, log P(prompt[i] | prompt[..i]) with the argmax token and
/// its log-probability at that position; then the generated tokens with the same three values.
#[derive(Default, Clone)]
pub struct ScoreOut { pub prompt: Vec<(f32, u32, f32)>, pub gen: Vec<(u32, f32, u32, f32)>, pub finish: &'static str, pub prefill_s: f64, pub decode_s: f64 }
#[derive(Default, Clone)]
pub struct GenStats { pub prefill_s: f64, pub decode_s: f64, pub rounds: u64, pub drafted: u64, pub accepted: u64, pub cached: u64 }
pub trait Engine: Send + Sync {
    /// Generate; call `emit(token)` per token, stop early when it returns false.
    fn generate(&self, r: &GenRequest, emit: &mut dyn FnMut(u32) -> bool) -> Result<GenStats, String>;
    /// Exact prompt log-probabilities (full-vocab log-softmax, full-precision head), then up to `max_tokens` generated
    /// tokens with their log-probabilities. Not every engine can do it.
    fn score(&self, _r: &GenRequest) -> Result<ScoreOut, String> { Err("prompt scoring is not supported by this engine".into()) }
}

/// Stub: echoes the prompt's last user turn (to test the API path end to end).
pub struct EchoEngine { pub im_start: u32 }
impl Engine for EchoEngine {
    fn generate(&self, r: &GenRequest, emit: &mut dyn FnMut(u32) -> bool) -> Result<GenStats, String> {
        let t0 = Instant::now();
        let st = r.prompt.iter().rposition(|&t| t == self.im_start).unwrap_or(0);
        let user = r.prompt[..st].iter().rposition(|&t| t == self.im_start).map(|i| i + 2).unwrap_or(0);
        let mut n = 0;
        for &t in &r.prompt[user..st.saturating_sub(2)] { if n >= r.max_tokens || !emit(t) { break; } n += 1; }
        Ok(GenStats { decode_s: t0.elapsed().as_secs_f64(), rounds: n as u64, ..Default::default() })
    }
}

pub struct Server { pub tok: Arc<Tokenizer>, pub engine: Arc<dyn Engine>, pub model: String, pub eos: Vec<u32>, pub think_end: Option<u32> }

impl Server {
    /// Generated tokens that are not rendered into `content` / `text` when the request keeps the OpenAI default
    /// `skip_special_tokens: true`: the tokenizer's special tokens (end-of-turn `<|im_end|>`, `<|endoftext|>`, `<|im_start|>`,
    /// vision/audio pads, reserved ids) except the markup the server parses out of the text itself (`<think>`, `</think>`,
    /// `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`). Without `ignore_eos` the end-of-turn tokens stop
    /// generation before they are rendered, so this only shows with `ignore_eos` (or a model that emits a stray control token).
    fn hidden_ids(&self, body: &Json) -> Vec<u32> {
        if !body.get("skip_special_tokens").and_then(|x| x.as_bool()).unwrap_or(true) { return vec![]; }
        let keep: Vec<u32> = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"]
            .iter().filter_map(|t| self.tok.id(t)).collect();
        let mut v: Vec<u32> = self.tok.special_ids.iter().copied().filter(|t| !keep.contains(t)).collect();
        for &e in &self.eos { if !v.contains(&e) && !keep.contains(&e) { v.push(e); } }
        v
    }
}

/// Incremental detokenizer: holds back an incomplete UTF-8 tail instead of emitting U+FFFD.
pub struct Detok { pend: Vec<u8> }
impl Detok {
    pub fn new() -> Detok { Detok { pend: vec![] } }
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pend.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pend) {
            Ok(s) => { let s = s.to_string(); self.pend.clear(); s }
            Err(e) => {
                let ok = e.valid_up_to();
                if e.error_len().is_none() { // incomplete tail: keep it
                    let s = String::from_utf8_lossy(&self.pend[..ok]).into_owned(); self.pend.drain(..ok); s
                } else { let s = String::from_utf8_lossy(&self.pend).into_owned(); self.pend.clear(); s }
            }
        }
    }
    pub fn flush(&mut self) -> String { let s = String::from_utf8_lossy(&self.pend).into_owned(); self.pend.clear(); s }
}

static REQ_ID: AtomicU64 = AtomicU64::new(1);
fn now() -> i64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() as i64 }
fn obj(v: Vec<(&str, Json)>) -> Json { Json::Obj(v.into_iter().map(|(k, v)| (k.to_string(), v)).collect()) }
fn s(x: &str) -> Json { Json::Str(x.to_string()) }

struct Req { method: String, path: String, headers: Vec<(String, String)>, body: Vec<u8> }

fn read_req(r: &mut BufReader<TcpStream>) -> std::io::Result<Option<Req>> {
    let mut line = String::new();
    if r.read_line(&mut line)? == 0 { return Ok(None); }
    let mut it = line.split_whitespace();
    let (method, path) = (it.next().unwrap_or("").to_string(), it.next().unwrap_or("").to_string());
    let mut headers = vec![]; let mut clen = 0usize;
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 { return Ok(None); }
        let h = h.trim_end();
        if h.is_empty() { break; }
        if let Some((k, v)) = h.split_once(':') {
            let (k, v) = (k.trim().to_ascii_lowercase(), v.trim().to_string());
            if k == "content-length" { clen = v.parse().unwrap_or(0); }
            headers.push((k, v));
        }
    }
    if clen > 64 << 20 { return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "body too large")); }
    let mut body = vec![0u8; clen];
    r.read_exact(&mut body)?;
    Ok(Some(Req { method, path, headers, body }))
}

fn respond(w: &mut TcpStream, code: u16, body: &str) -> std::io::Result<()> {
    let reason = match code { 200 => "OK", 400 => "Bad Request", 404 => "Not Found", _ => "Internal Server Error" };
    write!(w, "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{body}", body.len())?;
    w.flush()
}
fn err_body(msg: &str) -> String { obj(vec![("error", obj(vec![("message", s(msg)), ("type", s("invalid_request_error"))]))]).dump() }

impl Server {
    pub fn serve(self: Arc<Self>, addr: &str) -> std::io::Result<()> {
        let l = TcpListener::bind(addr)?;
        eprintln!("ferrite serving {} on {addr}", self.model);
        for c in l.incoming() {
            let c = match c { Ok(c) => c, Err(_) => continue };
            let me = self.clone();
            std::thread::spawn(move || { let _ = me.conn(c); });
        }
        Ok(())
    }
    fn conn(&self, c: TcpStream) -> std::io::Result<()> {
        c.set_nodelay(true)?;
        let mut r = BufReader::new(c.try_clone()?);
        let mut w = c;
        while let Some(req) = read_req(&mut r)? {
            match (req.method.as_str(), req.path.split('?').next().unwrap_or("")) {
                ("GET", "/v1/models") => respond(&mut w, 200, &obj(vec![("object", s("list")), ("data", Json::Arr(vec![obj(vec![("id", s(&self.model)), ("object", s("model")), ("owned_by", s("ferrite"))])]))]).dump())?,
                ("GET", "/health") => respond(&mut w, 200, "{}")?,
                ("POST", "/tokenize") => self.tokenize(&mut w, &req)?,
                ("POST", "/v1/chat/completions") => self.chat(&mut w, &req)?,
                ("POST", "/v1/completions") => self.completions(&mut w, &req)?,
                _ => respond(&mut w, 404, &err_body("not found"))?,
            }
        }
        Ok(())
    }

    fn tokenize(&self, w: &mut TcpStream, req: &Req) -> std::io::Result<()> {
        let body = match std::str::from_utf8(&req.body).map_err(|e| e.to_string()).and_then(Json::parse) { Ok(b) => b, Err(e) => return respond(w, 400, &err_body(&e)) };
        let text = body.get("prompt").or(body.get("text")).and_then(|x| x.as_str()).unwrap_or("");
        let ids = self.tok.encode(text);
        let resp = obj(vec![
            ("count", Json::Int(ids.len() as i64)),
            ("tokens", Json::Arr(ids.into_iter().map(|t| Json::Int(t as i64)).collect())),
        ]);
        respond(w, 200, &resp.dump())
    }

    fn chat(&self, w: &mut TcpStream, req: &Req) -> std::io::Result<()> {
        let body = match std::str::from_utf8(&req.body).map_err(|e| e.to_string()).and_then(Json::parse) { Ok(b) => b, Err(e) => return respond(w, 400, &err_body(&e)) };
        let kw = body.get("chat_template_kwargs");
        let opts = ChatOpts {
            enable_thinking: kw.and_then(|k| k.get("enable_thinking")).and_then(|x| x.as_bool()),
            reasoning_effort: body.get("reasoning_effort").or(kw.and_then(|k| k.get("reasoning_effort"))).and_then(|x| x.as_str()).map(|s| s.to_string()),
            preserve_thinking: kw.and_then(|k| k.get("preserve_thinking")).and_then(|x| x.as_bool()),
            add_generation_prompt: true,
        };
        let (segs, eff) = match chat::normalize(body.get("messages").and_then(|x| x.as_arr()).unwrap_or(&[]))
            .and_then(|m| chat::encode_segments(&m, body.get("tools").and_then(|x| x.as_arr()), &opts)) { Ok(p) => p, Err(e) => return respond(w, 400, &err_body(&e)) };
        let mut ids = vec![];
        for seg in &segs { self.tok.encode_segment(&seg.text, seg.allow_special, &mut ids); }
        let return_token_ids = body.get("return_token_ids").and_then(|x| x.as_bool()).unwrap_or(false);
        let ignore_eos = body.get("ignore_eos").and_then(|x| x.as_bool()).unwrap_or(false);
        let g = GenRequest { prompt: ids.clone(), max_tokens: body.get("max_tokens").or(body.get("max_completion_tokens")).and_then(|x| x.as_i64()).unwrap_or(4096) as usize,
                             temperature: body.get("temperature").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
                             stop_ids: if ignore_eos { vec![] } else { self.eos.clone() },
                             top_p: body.get("top_p").and_then(|x| x.as_f64()).unwrap_or(0.95) as f32,
                             top_k: body.get("top_k").and_then(|x| x.as_i64()).map(|k| if k <= 0 { 0 } else { k as usize }).unwrap_or(20),
                             seed: body.get("seed").and_then(|x| x.as_i64()).map(|x| x as u64),
                             think_end: if eff != "off" { self.think_end } else { None }, salt: salt_of(&body) };
        let thinking = eff != "off";
        let stream = body.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
        let tools = body.get("tools").and_then(|x| x.as_arr()).unwrap_or(&[]);
        let has_tools = !tools.is_empty();
        let req_num = REQ_ID.fetch_add(1, Ordering::Relaxed);
        let id = format!("chatcmpl-ferrite{:016x}", req_num);
        let created = Json::Int(now());
        let mut det = Detok::new(); let mut text = String::new(); let mut rtext = String::new(); let mut n = 0usize; let mut finish = "length";
        let mut out_ids: Vec<Json> = vec![];
        let mut in_think = thinking; let think_end = self.think_end; let mut skip_nl = false;
        let mut in_tool = false; let mut pending = String::new(); let mut tool_buf = String::new();
        let chunk = |delta: Json, fin: Json, extra: Vec<(&str, Json)>| -> String {
            let mut v = vec![("id", s(&id)), ("object", s("chat.completion.chunk")), ("created", created.clone()), ("model", s(&self.model)),
                             ("choices", Json::Arr(vec![obj(vec![("index", Json::Int(0)), ("delta", delta), ("finish_reason", fin)])]))];
            v.extend(extra);
            format!("data: {}\n\n", obj(v).dump())
        };
        let mut io_err = None;
        if stream {
            write!(w, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
            write!(w, "{}", chunk(obj(vec![("role", s("assistant"))]), Json::Null, vec![]))?; w.flush()?;
        }
        let eos = if ignore_eos { vec![] } else { self.eos.clone() };
        let hidden = self.hidden_ids(&body);
        let res = self.engine.generate(&g, &mut |t| {
            if eos.contains(&t) { finish = "stop"; return false; }
            n += 1;
            if return_token_ids { out_ids.push(Json::Int(t as i64)); }
            if hidden.contains(&t) { return n < g.max_tokens; }
            if in_think && Some(t) == think_end {
                let tail = det.flush();
                if stream && !tail.is_empty() {
                    if let Err(e) = write!(w, "{}", chunk(obj(vec![("reasoning_content", s(&tail))]), Json::Null, vec![])).and_then(|_| w.flush()) { io_err = Some(e); return false; }
                }
                rtext += &tail; in_think = false; skip_nl = true;
                return n < g.max_tokens;
            }
            let mut piece = det.push(&self.tok.decode_bytes(&[t]));
            if skip_nl && !piece.is_empty() { let p2 = piece.trim_start_matches('\n').to_string(); if !p2.is_empty() { skip_nl = false; } piece = p2; }
            if in_think {
                if stream && !piece.is_empty() {
                    if let Err(e) = write!(w, "{}", chunk(obj(vec![("reasoning_content", s(&piece))]), Json::Null, vec![])).and_then(|_| w.flush()) { io_err = Some(e); return false; }
                }
                rtext += &piece;
            } else {
                text += &piece;
                if stream && !piece.is_empty() {
                    if !has_tools {
                        if let Err(e) = write!(w, "{}", chunk(obj(vec![("content", s(&piece))]), Json::Null, vec![])).and_then(|_| w.flush()) { io_err = Some(e); return false; }
                    } else if in_tool {
                        tool_buf += &piece;
                    } else {
                        pending += &piece;
                        if let Some(pos) = pending.find("<tool_call>") {
                            let pre = pending[..pos].trim_end_matches('\n').to_string();
                            if !pre.is_empty() {
                                if let Err(e) = write!(w, "{}", chunk(obj(vec![("content", s(&pre))]), Json::Null, vec![])).and_then(|_| w.flush()) { io_err = Some(e); return false; }
                            }
                            tool_buf.push_str(&pending[pos..]);
                            pending.clear();
                            in_tool = true;
                        } else {
                            // Hold back only a trailing prefix of "<tool_call>" (at most 10 bytes)
                            let tag = "<tool_call>";
                            let mut hold = 0usize;
                            for k in (1..tag.len().min(pending.len() + 1)).rev() {
                                if pending.ends_with(&tag[..k]) { hold = k; break; }
                            }
                            let safe = pending.len() - hold;
                            if safe > 0 {
                                let emit_s = pending[..safe].to_string();
                                pending.drain(..safe);
                                if let Err(e) = write!(w, "{}", chunk(obj(vec![("content", s(&emit_s))]), Json::Null, vec![])).and_then(|_| w.flush()) { io_err = Some(e); return false; }
                            }
                        }
                    }
                }
            }
            n < g.max_tokens
        });
        if let Some(e) = io_err { return Err(e); }
        let st = match res {
            Ok(s) => s,
            Err(e) => {
                if stream {
                    let _ = write!(w, "data: {}\n\ndata: [DONE]\n\n", err_body(&e));
                    let _ = w.flush();
                    let _ = w.shutdown(std::net::Shutdown::Both);
                    return Ok(());
                }
                return respond(w, 500, &err_body(&e));
            }
        };
        let tail = det.flush();
        if in_think { rtext += &tail; } else { text += &tail; if in_tool { tool_buf += &tail; } else { pending += &tail; } }
        let rtext = rtext.trim_end_matches('\n').to_string();
        let usage = obj(vec![("prompt_tokens", Json::Int(ids.len() as i64)), ("completion_tokens", Json::Int(n as i64)), ("total_tokens", Json::Int((ids.len() + n) as i64))]);
        let tf = obj(vec![("prefill_s", Json::Num(st.prefill_s)), ("decode_s", Json::Num(st.decode_s)), ("rounds", Json::Int(st.rounds as i64)),
                          ("drafted", Json::Int(st.drafted as i64)), ("accepted", Json::Int(st.accepted as i64)), ("cached", Json::Int(st.cached as i64)), ("engine", s("ferrite"))]);
        if stream {
            if in_think && !tail.is_empty() {
                write!(w, "{}", chunk(obj(vec![("reasoning_content", s(&tail))]), Json::Null, vec![]))?;
            } else if !in_think {
                if !has_tools {
                    if !tail.is_empty() { write!(w, "{}", chunk(obj(vec![("content", s(&tail))]), Json::Null, vec![]))?; }
                } else {
                    if !pending.is_empty() {
                        if let Some(pos) = pending.find("<tool_call>") {
                            let pre = pending[..pos].trim_end_matches('\n');
                            if !pre.is_empty() { write!(w, "{}", chunk(obj(vec![("content", s(pre))]), Json::Null, vec![]))?; }
                            tool_buf.push_str(&pending[pos..]);
                            in_tool = true;
                        } else {
                            write!(w, "{}", chunk(obj(vec![("content", s(&pending))]), Json::Null, vec![]))?;
                        }
                    }
                    if in_tool && !tool_buf.is_empty() {
                        let (rem, calls) = crate::tools::parse(&tool_buf, tools, req_num);
                        if !rem.is_empty() { write!(w, "{}", chunk(obj(vec![("content", s(&rem))]), Json::Null, vec![]))?; }
                        if !calls.is_empty() {
                            finish = "tool_calls";
                            let indexed: Vec<Json> = calls.into_iter().enumerate().map(|(idx, c)| match c {
                                Json::Obj(mut pairs) => { pairs.insert(0, ("index".into(), Json::Int(idx as i64))); Json::Obj(pairs) }
                                other => other,
                            }).collect();
                            write!(w, "{}", chunk(obj(vec![("tool_calls", Json::Arr(indexed))]), Json::Null, vec![]))?;
                        }
                    }
                }
            }
            write!(w, "{}", chunk(obj(vec![]), s(finish), vec![("tensorfold", tf), ("usage", usage)]))?;
            write!(w, "data: [DONE]\n\n")?; w.flush()?;
            let _ = w.shutdown(std::net::Shutdown::Both);
            return Ok(());
        }
        let (text, calls) = crate::tools::parse(&text, tools, req_num);
        let mut msg = vec![("role", s("assistant")), ("content", s(&text)), ("reasoning_content", if thinking { s(&rtext) } else { Json::Null })];
        if !calls.is_empty() { finish = "tool_calls"; msg.push(("tool_calls", Json::Arr(calls))); }
        let mut ch0 = vec![("index", Json::Int(0)), ("message", obj(msg)), ("finish_reason", s(finish))];
        if return_token_ids { ch0.push(("token_ids", Json::Arr(out_ids))); }
        let mut resp_v = vec![("id", s(&id)), ("object", s("chat.completion")), ("created", created), ("model", s(&self.model)),
                              ("choices", Json::Arr(vec![obj(ch0)])),
                              ("usage", usage), ("tensorfold", tf)];
        if return_token_ids { resp_v.push(("prompt_token_ids", Json::Arr(ids.iter().map(|&x| Json::Int(x as i64)).collect()))); }
        let resp = obj(resp_v);
        respond(w, 200, &resp.dump())
    }
}

/// Prefix-cache namespace of a request: FNV-1a of its `cache_salt` string (0 = no salt).
fn salt_of(body: &Json) -> u64 {
    match body.get("cache_salt").and_then(|x| x.as_str()) {
        Some(st) if !st.is_empty() => {
            let mut h = 0xcbf29ce484222325u64;
            for b in st.bytes() { h = (h ^ b as u64).wrapping_mul(0x100000001b3); }
            if h == 0 { 1 } else { h }
        }
        _ => 0,
    }
}

/// A float for the JSON body (non-finite values become null).
fn fnum(x: f32) -> Json { if x.is_finite() { Json::Num(x as f64) } else { Json::Null } }

/// Stop-string scanner for streamed text: holds back a tail that could still grow into a stop string.
struct StopScan { stops: Vec<String>, text: String, sent: usize, hit: bool }
impl StopScan {
    fn new(stops: Vec<String>) -> StopScan { StopScan { stops, text: String::new(), sent: 0, hit: false } }
    /// Append `piece`; returns the text that is safe to emit now. After a stop string is found, `hit` is set and the text
    /// ends right before it.
    fn push(&mut self, piece: &str) -> String {
        let from = self.text.len().saturating_sub(self.stops.iter().map(|x| x.len()).max().unwrap_or(0));
        self.text.push_str(piece);
        if let Some(p) = self.stops.iter().filter(|x| !x.is_empty()).filter_map(|x| self.text[floor_cb(&self.text, from)..].find(x.as_str()).map(|i| i + floor_cb(&self.text, from))).min() {
            self.text.truncate(p); self.hit = true;
            return self.take(self.text.len());
        }
        let hold = self.stops.iter().map(|x| x.len().saturating_sub(1)).max().unwrap_or(0);
        let upto = floor_cb(&self.text, self.text.len().saturating_sub(hold)).max(self.sent);
        self.take(upto)
    }
    fn take(&mut self, upto: usize) -> String { let s = self.text[self.sent..upto].to_string(); self.sent = upto; s }
    fn flush(&mut self) -> String { let n = self.text.len(); self.take(n) }
}
fn floor_cb(s: &str, mut i: usize) -> usize { i = i.min(s.len()); while i > 0 && !s.is_char_boundary(i) { i -= 1; } i }

impl Server {
    /// OpenAI-style text completions. `prompt` is a string or a list of token ids (one prompt per request). With `logprobs`,
    /// `echo` + `logprobs` or `prompt_logprobs`, the request runs the engine's exact scoring path (full-vocab log-softmax from
    /// the full-precision lm_head, no drafting); otherwise it is ordinary generation through the batch scheduler.
    fn completions(&self, w: &mut TcpStream, req: &Req) -> std::io::Result<()> {
        let body = match std::str::from_utf8(&req.body).map_err(|e| e.to_string()).and_then(Json::parse) { Ok(b) => b, Err(e) => return respond(w, 400, &err_body(&e)) };
        // Prompt: text, token ids, or a one-element list of either.
        let pj = match body.get("prompt") { Some(Json::Arr(v)) if v.len() == 1 && !matches!(v[0], Json::Int(_)) => Some(&v[0]), x => x };
        let (ids, prompt_text): (Vec<u32>, Option<String>) = match pj {
            Some(Json::Str(t)) => (self.tok.encode(t), Some(t.clone())),
            Some(Json::Arr(v)) => {
                let mut ids = Vec::with_capacity(v.len());
                for x in v {
                    match x { Json::Int(i) if *i >= 0 && (*i as usize) < crate::model::VOCAB => ids.push(*i as u32),
                              _ => return respond(w, 400, &err_body("prompt must be a string or a list of token ids (one prompt per request)")) }
                }
                (ids, None)
            }
            _ => return respond(w, 400, &err_body("prompt must be a string or a list of token ids")),
        };
        if ids.is_empty() { return respond(w, 400, &err_body("prompt is empty")); }
        if body.get("n").and_then(|x| x.as_i64()).unwrap_or(1) != 1 || body.get("best_of").and_then(|x| x.as_i64()).unwrap_or(1) != 1 {
            return respond(w, 400, &err_body("only n = 1 is supported"));
        }
        if body.get("suffix").map(|x| !matches!(x, Json::Null)).unwrap_or(false) { return respond(w, 400, &err_body("suffix is not supported")); }
        let ignore_eos = body.get("ignore_eos").and_then(|x| x.as_bool()).unwrap_or(false);
        let echo = body.get("echo").and_then(|x| x.as_bool()).unwrap_or(false);
        let logprobs = body.get("logprobs").and_then(|x| match x { Json::Bool(true) => Some(1), Json::Bool(false) => None, j => j.as_i64() }).map(|k| k.max(0) as usize);
        let prompt_lp = body.get("prompt_logprobs").and_then(|x| x.as_i64()).map(|k| k.max(0) as usize);
        let stream = body.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
        let include_usage = body.get("stream_options").and_then(|o| o.get("include_usage")).and_then(|x| x.as_bool()).unwrap_or(false);
        let stops: Vec<String> = match body.get("stop") {
            Some(Json::Str(x)) => vec![x.clone()],
            Some(Json::Arr(v)) => v.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).filter(|x| !x.is_empty()).collect(),
            _ => vec![],
        };
        let max_tokens = body.get("max_tokens").and_then(|x| x.as_i64()).unwrap_or(16).max(0) as usize;
        let g = GenRequest {
            prompt: ids.clone(), max_tokens,
            temperature: body.get("temperature").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
            stop_ids: if ignore_eos { vec![] } else { self.eos.clone() },
            top_p: body.get("top_p").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
            top_k: body.get("top_k").and_then(|x| x.as_i64()).map(|k| if k <= 0 { 0 } else { k as usize }).unwrap_or(0),
            seed: body.get("seed").and_then(|x| x.as_i64()).map(|x| x as u64),
            think_end: None, salt: salt_of(&body),
        };
        let req_num = REQ_ID.fetch_add(1, Ordering::Relaxed);
        let id = format!("cmpl-ferrite{:016x}", req_num);
        let created = Json::Int(now());
        let np = ids.len();
        let ptext = || prompt_text.clone().unwrap_or_else(|| self.tok.decode(&ids));
        let usage = |nc: usize, cached: u64| obj(vec![("prompt_tokens", Json::Int(np as i64)), ("completion_tokens", Json::Int(nc as i64)),
            ("total_tokens", Json::Int((np + nc) as i64)), ("prompt_tokens_details", obj(vec![("cached_tokens", Json::Int(cached as i64))]))]);
        let chunk = |text: &str, lp: Json, fin: Json| -> String {
            format!("data: {}\n\n", obj(vec![("id", s(&id)), ("object", s("text_completion")), ("created", created.clone()), ("model", s(&self.model)),
                ("choices", Json::Arr(vec![obj(vec![("index", Json::Int(0)), ("text", s(text)), ("logprobs", lp), ("finish_reason", fin)])]))]).dump())
        };
        let tstr = |t: u32| String::from_utf8_lossy(&self.tok.decode_bytes(&[t])).into_owned();

        if logprobs.is_some() || prompt_lp.is_some() {
            // Exact scoring path.
            let sc = match self.engine.score(&g) {
                Ok(x) => x,
                Err(e) => return respond(w, if e.contains("not supported") { 400 } else { 500 }, &err_body(&e)),
            };
            // Generated text, cut at a stop string (tokens after the cut are dropped).
            let mut scan = StopScan::new(stops);
            let mut gen_text = String::new();
            let mut det = Detok::new();
            let mut ngen = 0usize;
            let mut finish = if sc.finish.is_empty() { "length" } else { sc.finish };
            let hidden = self.hidden_ids(&body);
            for &(t, ..) in &sc.gen {
                ngen += 1;
                if !ignore_eos && self.eos.contains(&t) { break; }
                if hidden.contains(&t) { continue; }
                gen_text += &scan.push(&det.push(&self.tok.decode_bytes(&[t])));
                if scan.hit { finish = "stop"; break; }
            }
            if !scan.hit { gen_text += &scan.push(&det.flush()); gen_text += &scan.flush(); if scan.hit { finish = "stop"; } }
            let mut text = String::new();
            let (mut toks, mut tlp, mut top, mut off): (Vec<Json>, Vec<Json>, Vec<Json>, Vec<Json>) = (vec![], vec![], vec![], vec![]);
            let mut char_off = 0usize;
            let mut push_tok = |t: u32, lp: Option<f32>, tops: Option<Vec<(u32, f32)>>| {
                let ts = tstr(t);
                off.push(Json::Int(char_off as i64)); char_off += ts.chars().count();
                toks.push(Json::Str(ts));
                tlp.push(lp.map(fnum).unwrap_or(Json::Null));
                top.push(match tops {
                    Some(v) => { let mut o: Vec<(String, Json)> = vec![]; for (id, l) in v { let k = tstr(id); if !o.iter().any(|x| x.0 == k) { o.push((k, fnum(l))); } } Json::Obj(o) }
                    None => Json::Null,
                });
            };
            if echo {
                text += &ptext();
                push_tok(ids[0], None, None);
                for (i, &(lp, t1, l1)) in sc.prompt.iter().enumerate() {
                    let t = ids[i + 1];
                    push_tok(t, Some(lp), if logprobs.unwrap_or(0) > 0 { Some(if t1 == t { vec![(t, lp)] } else { vec![(t1, l1), (t, lp)] }) } else { None });
                }
            }
            text += &gen_text;
            for &(t, lp, t1, l1) in sc.gen.iter().take(ngen) {
                push_tok(t, Some(lp), if logprobs.unwrap_or(0) > 0 { Some(if t1 == t { vec![(t, lp)] } else { vec![(t1, l1), (t, lp)] }) } else { None });
            }
            let lpj = if logprobs.is_some() {
                obj(vec![("tokens", Json::Arr(toks)), ("token_logprobs", Json::Arr(tlp)), ("top_logprobs", Json::Arr(top)), ("text_offset", Json::Arr(off))])
            } else { Json::Null };
            let mut ch0 = vec![("index", Json::Int(0)), ("text", s(&text)), ("logprobs", lpj), ("finish_reason", s(finish))];
            if let Some(k) = prompt_lp {
                let mut v = vec![Json::Null];
                for (i, &(lp, t1, l1)) in sc.prompt.iter().enumerate() {
                    let t = ids[i + 1];
                    let ent = |id: u32, l: f32, rank: i64| (id.to_string(), obj(vec![("logprob", fnum(l)), ("rank", Json::Int(rank)), ("decoded_token", s(&tstr(id)))]));
                    let mut o = vec![ent(t, lp, if t == t1 { 1 } else { 2 })];
                    if k > 0 && t1 != t { o.push(ent(t1, l1, 1)); }
                    v.push(Json::Obj(o));
                }
                ch0.push(("prompt_logprobs", Json::Arr(v)));
            }
            let tf = obj(vec![("prefill_s", Json::Num(sc.prefill_s)), ("decode_s", Json::Num(sc.decode_s)), ("engine", s("ferrite")), ("path", s("score"))]);
            if stream {
                write!(w, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
                let lp = obj(ch0.iter().filter(|x| x.0 != "index" && x.0 != "text" && x.0 != "finish_reason").map(|x| (x.0, x.1.clone())).collect());
                write!(w, "{}", chunk(&text, lp.get("logprobs").cloned().unwrap_or(Json::Null), s(finish)))?;
                if include_usage {
                    write!(w, "data: {}\n\n", obj(vec![("id", s(&id)), ("object", s("text_completion")), ("created", created.clone()), ("model", s(&self.model)),
                        ("choices", Json::Arr(vec![])), ("usage", usage(ngen, 0))]).dump())?;
                }
                write!(w, "data: [DONE]\n\n")?; w.flush()?;
                let _ = w.shutdown(std::net::Shutdown::Both);
                return Ok(());
            }
            let resp = obj(vec![("id", s(&id)), ("object", s("text_completion")), ("created", created), ("model", s(&self.model)),
                                ("choices", Json::Arr(vec![obj(ch0)])), ("usage", usage(ngen, 0)), ("tensorfold", tf)]);
            return respond(w, 200, &resp.dump());
        }

        // Ordinary generation through the batch scheduler (same prefill / decode as chat).
        if stream {
            write!(w, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
            if echo { write!(w, "{}", chunk(&ptext(), Json::Null, Json::Null))?; }
            w.flush()?;
        }
        let mut det = Detok::new(); let mut scan = StopScan::new(stops);
        let mut text = if echo && !stream { ptext() } else { String::new() };
        let mut n = 0usize; let mut finish = "length"; let mut io_err = None;
        let eos = g.stop_ids.clone();
        let hidden = self.hidden_ids(&body);
        let res = if max_tokens == 0 { Ok(GenStats::default()) } else { self.engine.generate(&g, &mut |t| {
            if eos.contains(&t) { finish = "stop"; return false; }
            n += 1;
            if hidden.contains(&t) { return n < max_tokens; }
            let piece = scan.push(&det.push(&self.tok.decode_bytes(&[t])));
            if !piece.is_empty() {
                text += &piece;
                if stream {
                    if let Err(e) = write!(w, "{}", chunk(&piece, Json::Null, Json::Null)).and_then(|_| w.flush()) { io_err = Some(e); return false; }
                }
            }
            if scan.hit { finish = "stop"; return false; }
            n < max_tokens
        }) };
        if let Some(e) = io_err { return Err(e); }
        let st = match res {
            Ok(x) => x,
            // A stop string ended the request from this side: the engine drops a cancelled request without final stats.
            Err(_) if scan.hit => GenStats::default(),
            Err(e) => {
                if stream {
                    let _ = write!(w, "data: {}\n\ndata: [DONE]\n\n", err_body(&e));
                    let _ = w.flush();
                    let _ = w.shutdown(std::net::Shutdown::Both);
                    return Ok(());
                }
                return respond(w, if e.contains("limit") { 400 } else { 500 }, &err_body(&e));
            }
        };
        let tail = if scan.hit { String::new() } else { let t = scan.push(&det.flush()); t + &scan.flush() };
        if scan.hit { finish = "stop"; }
        text += &tail;
        let tf = obj(vec![("prefill_s", Json::Num(st.prefill_s)), ("decode_s", Json::Num(st.decode_s)), ("rounds", Json::Int(st.rounds as i64)),
                          ("drafted", Json::Int(st.drafted as i64)), ("accepted", Json::Int(st.accepted as i64)), ("cached", Json::Int(st.cached as i64)), ("engine", s("ferrite"))]);
        if stream {
            if !tail.is_empty() { write!(w, "{}", chunk(&tail, Json::Null, Json::Null))?; }
            write!(w, "{}", chunk("", Json::Null, s(finish)))?;
            if include_usage {
                write!(w, "data: {}\n\n", obj(vec![("id", s(&id)), ("object", s("text_completion")), ("created", created.clone()), ("model", s(&self.model)),
                    ("choices", Json::Arr(vec![])), ("usage", usage(n, st.cached)), ("tensorfold", tf)]).dump())?;
            }
            write!(w, "data: [DONE]\n\n")?; w.flush()?;
            let _ = w.shutdown(std::net::Shutdown::Both);
            return Ok(());
        }
        let resp = obj(vec![("id", s(&id)), ("object", s("text_completion")), ("created", created), ("model", s(&self.model)),
                            ("choices", Json::Arr(vec![obj(vec![("index", Json::Int(0)), ("text", s(&text)), ("logprobs", Json::Null), ("finish_reason", s(finish))])])),
                            ("usage", usage(n, st.cached)), ("tensorfold", tf)]);
        respond(w, 200, &resp.dump())
    }
}
