//! Exact Qwen4 chat protocol encoder matching `encoding_qwen4.py` (Qwen4-35B-A3B-NVFP4).
//! Emits `(text, allow_special)` segments so control tokens are only tokenized in scaffolding
//! and user/tool data can never inject control tokens.
#![allow(dead_code)]
use crate::json::{py_dumps, Json};

#[derive(Default, Clone)]
pub struct ChatOpts {
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub preserve_thinking: Option<bool>,
    pub add_generation_prompt: bool,
}

#[derive(Debug, Clone)]
pub struct Segment {
    pub text: String,
    pub allow_special: bool,
}

pub fn py_strip(s: &str) -> &str {
    let ws = |c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c);
    s.trim_matches(ws)
}

fn role(m: &Json) -> &str { m.get("role").and_then(|x| x.as_str()).unwrap_or("") }

fn content_text(c: Option<&Json>) -> Result<String, String> {
    match c {
        None | Some(Json::Null) => Ok(String::new()),
        Some(Json::Str(s)) => Ok(s.clone()),
        Some(Json::Arr(v)) => {
            let mut t = String::new();
            for p in v {
                match p {
                    Json::Str(s) => t.push_str(s),
                    _ => {
                        let ptype = p.get("type").and_then(|x| x.as_str()).unwrap_or("");
                        if ptype == "text" {
                            t.push_str(p.get("text").and_then(|x| x.as_str()).unwrap_or(""));
                        } else {
                            return Err(format!("unsupported content part type: {ptype}"));
                        }
                    }
                }
            }
            Ok(t)
        }
        Some(other) => Ok(other.dump()),
    }
}

fn set(m: &Json, k: &str, v: Json) -> Json {
    let mut o: Vec<(String, Json)> = m.as_obj().unwrap_or(&[]).to_vec();
    if let Some(e) = o.iter_mut().find(|(a, _)| a == k) { e.1 = v; } else { o.push((k.to_string(), v)); }
    Json::Obj(o)
}

/// Thinking level for requests that set none: FERRITE_THINK (off/low/high/xhigh), default high.
fn default_effort() -> &'static str {
    match std::env::var("FERRITE_THINK").as_deref() { Ok("off") => "off", Ok("low") => "low", Ok("xhigh") => "xhigh", _ => "high" }
}

/// Normalize thinking controls per Qwen4ChatEncoder.normalize_thinking_controls.
pub fn effective_effort(enable_thinking: Option<bool>, reasoning_effort: Option<&str>) -> Result<&'static str, String> {
    let re = match reasoning_effort {
        None => None,
        Some("xhigh") => Some("xhigh"),
        Some("high") => Some("high"),
        Some("low") | Some("minimal") => Some("low"),
        Some("medium") => Some("high"),
        Some("off") | Some("none") => Some("off"),
        Some(other) => return Err(format!("unsupported reasoning_effort: {other}")),
    };
    match (enable_thinking, re) {
        (None, None) => Ok(default_effort()),
        (Some(true), None) => Ok(match default_effort() { "off" => "high", e => e }),
        (None, Some(e)) => Ok(e),
        (Some(false), None) | (Some(false), Some("off")) => Ok("off"),
        (Some(true), Some(e)) if e != "off" => Ok(e),
        _ => Err(format!("conflicting thinking settings: enable_thinking={enable_thinking:?} reasoning_effort={reasoning_effort:?}")),
    }
}

/// Normalize messages (developer -> system, reasoning -> reasoning_content, preserve_thinking).
pub fn normalize(messages: &[Json]) -> Result<Vec<Json>, String> {
    if messages.is_empty() { return Err("messages must be a non-empty list".into()); }
    let mut out = Vec::with_capacity(messages.len());
    for m in messages {
        if m.as_obj().is_none() { return Err("each message must be an object".into()); }
        let r = role(m);
        let mapped_role = if r == "developer" { "system" } else { r };
        if !["system", "user", "assistant", "tool"].contains(&mapped_role) {
            return Err(format!("unsupported message role: {r}"));
        }
        let mut item = set(m, "role", Json::Str(mapped_role.into()));
        item = set(&item, "content", Json::Str(content_text(m.get("content"))?));
        if item.get("reasoning_content").is_none() {
            if let Some(rv) = m.get("reasoning") {
                item = set(&item, "reasoning_content", rv.clone());
            }
        }
        out.push(item);
    }
    Ok(out)
}

fn norm_tool(t: &Json) -> Result<Json, String> {
    if t.as_obj().is_none() { return Err("tool must be an object".into()); }
    if t.get("type").and_then(|x| x.as_str()) == Some("function") && t.get("function").is_some() {
        return Ok(t.clone());
    }
    if let Some(f) = t.get("function") {
        return Ok(Json::Obj(vec![("type".into(), Json::Str("function".into())), ("function".into(), f.clone())]));
    }
    Ok(Json::Obj(vec![("type".into(), Json::Str("function".into())), ("function".into(), t.clone())]))
}

fn push_sp(segs: &mut Vec<Segment>, text: &str) {
    if !text.is_empty() { segs.push(Segment { text: text.into(), allow_special: true }); }
}
fn push_dt(segs: &mut Vec<Segment>, text: &str) {
    if !text.is_empty() { segs.push(Segment { text: text.into(), allow_special: false }); }
}

fn render_tools_block(segs: &mut Vec<Segment>, tools: &[Json]) {
    push_sp(segs, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for t in tools {
        push_dt(segs, &py_dumps(t));
        push_sp(segs, "\n");
    }
    push_sp(segs, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    push_sp(segs, "<tool_call>\n");
    push_dt(segs, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
    push_sp(segs, "</tool_call>");
}

/// Encode messages + tools into Qwen4 segments matching `Qwen4ChatEncoder.encode`.
pub fn encode_segments(messages: &[Json], tools: Option<&[Json]>, o: &ChatOpts) -> Result<(Vec<Segment>, &'static str), String> {
    let effort = effective_effort(o.enable_thinking, o.reasoning_effort.as_deref())?;
    let mut msgs = messages.to_vec();
    if o.preserve_thinking == Some(false) {
        if let Some(last_user) = msgs.iter().rposition(|m| role(m) == "user") {
            for (i, m) in msgs.iter_mut().enumerate() {
                if i < last_user && role(m) == "assistant" {
                    *m = set(m, "reasoning_content", Json::Str(String::new()));
                }
            }
        }
    }

    let mut tools_norm = vec![];
    if let Some(ts) = tools {
        for t in ts { tools_norm.push(norm_tool(t)?); }
    }

    // Qwen4 prepends reasoning effort instruction as its own leading system turn.
    msgs.insert(0, Json::Obj(vec![
        ("role".into(), Json::Str("system".into())),
        ("content".into(), Json::Str(format!("Reasoning effort is set to {effort}."))),
    ]));

    let tools_target = if !tools_norm.is_empty() { Some(0usize) } else { None };
    let mut segs: Vec<Segment> = vec![];

    for (i, m) in msgs.iter().enumerate() {
        let c = m.get("content").and_then(|x| x.as_str()).unwrap_or("");
        match role(m) {
            "system" => {
                push_sp(&mut segs, "<|im_start|>system\n");
                push_dt(&mut segs, c);
                if tools_target == Some(i) {
                    if !c.is_empty() { push_sp(&mut segs, "\n\n"); }
                    render_tools_block(&mut segs, &tools_norm);
                }
                push_sp(&mut segs, "<|im_end|>\n");
            }
            "user" => {
                push_sp(&mut segs, "<|im_start|>user\n");
                push_dt(&mut segs, c);
                push_sp(&mut segs, "<|im_end|>\n");
            }
            "tool" => {
                push_sp(&mut segs, "<|im_start|>tool\n");
                push_dt(&mut segs, c);
                push_sp(&mut segs, "\n<|im_end|>\n");
            }
            "assistant" => {
                push_sp(&mut segs, "<|im_start|>assistant\n");
                let rc = m.get("reasoning_content").and_then(|x| x.as_str()).unwrap_or("");
                push_sp(&mut segs, "<think>");
                push_dt(&mut segs, py_strip(rc));
                push_sp(&mut segs, "</think>");
                let trimmed = py_strip(c);
                push_dt(&mut segs, trimmed);
                if let Some(Json::Arr(calls)) = m.get("tool_calls") {
                    for tc in calls {
                        let f = tc.get("function").unwrap_or(tc);
                        let name = f.get("name").and_then(|x| x.as_str()).unwrap_or("");
                        let mut body = format!("<function={name}>\n");
                        let args_obj = match f.get("arguments") {
                            Some(Json::Obj(v)) => Some(v.clone()),
                            Some(Json::Str(s)) if !s.trim().is_empty() => match Json::parse(s) {
                                Ok(Json::Obj(v)) => Some(v),
                                _ => None,
                            },
                            _ => None,
                        };
                        if let Some(pairs) = args_obj {
                            for (k, v) in pairs {
                                body.push_str("<parameter=");
                                body.push_str(&k);
                                body.push_str(">\n");
                                match v {
                                    Json::Str(s) => body.push_str(&s),
                                    other => body.push_str(&py_dumps(&other)),
                                }
                                body.push_str("\n</parameter>\n");
                            }
                        }
                        body.push_str("</function>\n");
                        push_sp(&mut segs, "<tool_call>\n");
                        push_dt(&mut segs, &body);
                        push_sp(&mut segs, "</tool_call>");
                    }
                }
                push_sp(&mut segs, "<|im_end|>");
                push_sp(&mut segs, "\n");
            }
            other => return Err(format!("unsupported message role: {other}")),
        }
    }

    if o.add_generation_prompt {
        push_sp(&mut segs, "<|im_start|>assistant\n");
        push_sp(&mut segs, "<think>");
        if effort == "off" {
            push_sp(&mut segs, "</think>");
        }
    }
    Ok((segs, effort))
}

pub fn render(messages: &[Json], tools: Option<&[Json]>, o: &ChatOpts) -> Result<String, String> {
    let (segs, _) = encode_segments(messages, tools, o)?;
    let mut s = String::new();
    for seg in segs { s.push_str(&seg.text); }
    Ok(s)
}
