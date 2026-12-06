//! Tool-call parsing of a reply (TensorFold server/tools.py subset: Qwen XML `<tool_call><function=NAME><parameter=K>V</parameter>
//! </function></tool_call>` and JSON `<tool_call>{"name":..,"arguments":..}</tool_call>`), values typed by the tool schema.
//! Malformed or unknown calls stay text.
use crate::json::Json;

fn find_ci(h: &str, n: &str, from: usize) -> Option<usize> { h[from..].to_ascii_lowercase().find(&n.to_ascii_lowercase()).map(|i| i + from) }

fn schemas(tools: &[Json]) -> Vec<(String, String, Vec<(String, Json)>)> {   // (lower name, name, properties)
    let mut v = vec![];
    for t in tools {
        let f = t.get("function").filter(|x| x.as_obj().is_some()).unwrap_or(t);
        let name = f.get("name").and_then(|x| x.as_str()).unwrap_or("").trim().to_string();
        if name.is_empty() { continue; }
        let props = f.get("parameters").or(f.get("input_schema")).and_then(|p| p.get("properties")).and_then(|p| p.as_obj()).map(|o| o.to_vec()).unwrap_or_default();
        v.push((name.to_lowercase(), name, props));
    }
    v
}

fn decode_param(val: &str, schema: Option<&Json>) -> Json {
    let kind = schema.and_then(|s| s.get("type")).and_then(|t| t.as_str()).unwrap_or("");
    if !["array", "object", "boolean", "integer", "number", "null"].contains(&kind) { return Json::Str(val.to_string()); }
    match Json::parse(val.trim()) {
        Ok(j) => {
            let ok = match (kind, &j) {
                ("array", Json::Arr(_)) | ("object", Json::Obj(_)) | ("boolean", Json::Bool(_)) | ("integer", Json::Int(_)) | ("null", Json::Null) => true,
                ("number", Json::Int(_)) | ("number", Json::Num(_)) => true,
                _ => false,
            };
            if ok { j } else { Json::Str(val.to_string()) }
        }
        Err(_) => match (kind, val.trim()) {
            ("boolean", "True") => Json::Bool(true), ("boolean", "False") => Json::Bool(false), ("null", "None") => Json::Null,
            _ => Json::Str(val.to_string()),
        },
    }
}

/// one block payload -> (raw name, arguments)
fn parse_block(b: &str, sch: &[(String, String, Vec<(String, Json)>)]) -> Option<(String, Json)> {
    let b = b.trim();
    if b.starts_with('{') {
        let j = Json::parse(b).ok()?;
        let f = j.get("function").filter(|x| x.as_obj().is_some()).unwrap_or(&j);
        let name = f.get("name").and_then(|x| x.as_str())?.trim().to_string();
        let args = match f.get("arguments").or(f.get("args")).or(f.get("parameters")) {
            Some(Json::Str(s)) => if s.trim().is_empty() { Json::Obj(vec![]) } else { Json::parse(s).ok()? },
            Some(o @ Json::Obj(_)) => o.clone(),
            None => Json::Obj(vec![]),
            _ => return None,
        };
        if args.as_obj().is_none() { return None; }
        return Some((name, args));
    }
    let lb = b.to_ascii_lowercase();
    if !lb.starts_with("<function=") || !lb.ends_with("</function>") { return None; }
    let gt = b.find('>')?;
    let name = b[10..gt].trim().to_string();
    if name.is_empty() || name.contains(char::is_whitespace) { return None; }
    let body = &b[gt + 1..b.len() - 11];
    let props = sch.iter().find(|s| s.0 == name.to_lowercase()).map(|s| s.2.clone()).unwrap_or_default();
    let mut args = vec![];
    let mut at = 0;
    let mut residue = String::new();
    while let Some(p0) = find_ci(body, "<parameter=", at) {
        residue += &body[at..p0];
        let g = body[p0..].find('>')? + p0;
        let key = body[p0 + 11..g].trim().to_string();
        let e = find_ci(body, "</parameter>", g)?;
        let mut v = &body[g + 1..e];
        if v.starts_with('\n') { v = &v[1..]; }
        if v.ends_with('\n') { v = &v[..v.len() - 1]; }
        let sc = props.iter().find(|p| p.0 == key).map(|p| &p.1);
        args.push((key, decode_param(v, sc)));
        at = e + 12;
    }
    residue += &body[at..];
    let _ = residue;   // TF ignores text between parameters when not "complete"
    Some((name, Json::Obj(args)))
}

/// (content without the parsed blocks, OpenAI tool_calls)
pub fn parse(text: &str, tools: &[Json], id_seed: u64) -> (String, Vec<Json>) {
    let sch = schemas(tools);
    if sch.is_empty() { return (text.to_string(), vec![]); }
    let mut calls = vec![];
    let mut out = String::new();
    let mut cur = 0;
    let mut n = 0u64;
    while let Some(s0) = find_ci(text, "<tool_call>", cur) {
        let Some(e0) = find_ci(text, "</tool_call>", s0 + 11) else { break };
        out += &text[cur..s0];
        let block = &text[s0 + 11..e0];
        let end = e0 + 12;
        match parse_block(block, &sch) {
            Some((raw, args)) if sch.iter().any(|s| s.0 == raw.to_lowercase()) => {
                let name = sch.iter().find(|s| s.0 == raw.to_lowercase()).unwrap().1.clone();
                n += 1;
                calls.push(Json::Obj(vec![
                    ("id".into(), Json::Str(format!("call_{:024x}", (id_seed as u128) << 32 | n as u128))),
                    ("type".into(), Json::Str("function".into())),
                    ("function".into(), Json::Obj(vec![("name".into(), Json::Str(name)), ("arguments".into(), Json::Str(args.dump()))])),
                ]));
            }
            _ => out += &text[s0..end],
        }
        cur = end;
    }
    out += &text[cur..];
    if calls.is_empty() { return (text.to_string(), vec![]); }
    (out.trim().to_string(), calls)
}

pub fn selftest() -> Result<(), Box<dyn std::error::Error>> {
    let tools = Json::parse(r#"[{"type":"function","function":{"name":"set_thermostat","parameters":{"type":"object","properties":{"temperature":{"type":"number"},"mode":{"type":"string"}}}}},{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"opts":{"type":"object"}}}}}]"#)?;
    let t = tools.as_arr().unwrap();
    let cases = [
        "I'll set it.\n<tool_call>\n<function=set_thermostat>\n<parameter=temperature>\n68\n</parameter>\n<parameter=mode>\nheat\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}\n</tool_call>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nSan José\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=opts>\n{\"unit\": \"c\"}\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=unknown_tool>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>",
        "plain answer, no calls",
    ];
    for c in cases { let (txt, calls) = parse(c, t, 1); println!("content={:?} calls={}", txt, Json::Arr(calls).dump()); }
    Ok(())
}
