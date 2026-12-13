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

pub struct GenRequest { pub prompt: Vec<u32>, pub max_tokens: usize, pub temperature: f32, pub stop_ids: Vec<u32>, pub top_p: f32, pub top_k: usize, pub seed: Option<u64>,
                       /// `</think>` id when generation starts inside a thinking block (enables the repetition guard there).
                       pub think_end: Option<u32> }
#[derive(Default, Clone)]
pub struct GenStats { pub prefill_s: f64, pub decode_s: f64, pub rounds: u64, pub drafted: u64, pub accepted: u64, pub cached: u64 }
pub trait Engine: Send + Sync {
    /// Generate; call `emit(token)` per token, stop early when it returns false.
    fn generate(&self, r: &GenRequest, emit: &mut dyn FnMut(u32) -> bool) -> Result<GenStats, String>;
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
        let g = GenRequest { prompt: ids.clone(), max_tokens: body.get("max_tokens").or(body.get("max_completion_tokens")).and_then(|x| x.as_i64()).unwrap_or(4096) as usize,
                             temperature: body.get("temperature").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32, stop_ids: self.eos.clone(),
                             top_p: body.get("top_p").and_then(|x| x.as_f64()).unwrap_or(0.95) as f32,
                             top_k: body.get("top_k").and_then(|x| x.as_i64()).map(|k| if k <= 0 { 0 } else { k as usize }).unwrap_or(20),
                             seed: body.get("seed").and_then(|x| x.as_i64()).map(|x| x as u64),
                             think_end: if eff != "off" { self.think_end } else { None } };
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
        let eos = self.eos.clone();
        let res = self.engine.generate(&g, &mut |t| {
            if eos.contains(&t) { finish = "stop"; return false; }
            n += 1;
            if return_token_ids { out_ids.push(Json::Int(t as i64)); }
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
