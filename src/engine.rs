//! Continuous-batching scheduler with unified token budget, prefix caching, MTP, and native CUDA-graphed DFlash2
//! (both greedy and exact lossless rejection sampling for temperature > 0).
use crate::dflash::{DraftTree, DF_TOPK, TREE_MAX};
use crate::model::{Model, Row};
use crate::server::{Engine, GenRequest, GenStats};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Instant;

enum Ev { Tok(u32), Done(GenStats), Err(String) }
struct Job { r: GenRequest, out: Sender<Ev>, cancel: Arc<AtomicBool>, t0: Instant }
struct Seq {
    drafts: Vec<u32>,
    df_cands: Vec<[u32; DF_TOPK]>,
    df_q: Vec<[f32; DF_TOPK]>,
    job: Job,
    next: usize,
    pos: usize,
    last: u32,
    ngen: usize,
    t_first: Option<Instant>,
    rng: u64,
    rounds: u64,
    toks: Vec<u32>,
    drafted: u64,
    accepted: u64,
    cached: usize,
    acc_ema: f32,
    is_pld: bool,
    /// Sampled-mode prompt-lookup health: EMA of accepted lookup drafts per round, and rounds left before retrying.
    pld_ema: f32,
    pld_cool: u32,
    pld_back: u32,
    /// Thinking-loop guard: still inside the thinking block, 8-gram -> last end index, pending action, detections so far.
    in_think: bool,
    grams: std::collections::HashMap<u64, u32>,
    guard_act: Option<GuardAct>,
    guard_hits: u32,
    /// Dual-SAM O(1) full-context 4-gram indices: prompt index (never evicted, 4 slots) + gen index (2 slots)
    sam_prompt: std::collections::HashMap<u64, [u32; 4]>,
    sam_gen: std::collections::HashMap<u64, [u32; 2]>,
    /// Last Dual-SAM accepted run length (accelerates post-edit re-lock to K=120!)
    pld_last_acc: usize,
    /// True if all tokens seen so far lie in DFlash2's compact 65,536 active sub-vocabulary
    in_sub_vocab: bool,
    /// Pending DDTree draft tree for single-stream TreeWY verification
    draft_tree: Option<DraftTree>,
}
#[derive(Clone, Copy)]
enum GuardAct { Ban(u32), Force(u32) }


pub struct BatchEngine { tx: Mutex<Sender<Job>> }

fn env_usize(k: &str, d: usize) -> usize { std::env::var(k).ok().and_then(|x| x.parse().ok()).unwrap_or(d) }

impl BatchEngine {
    pub fn start(view: &str) -> Result<BatchEngine, String> {
        let (tx, rx) = channel::<Job>();
        let (rtx, rrx) = channel::<Result<(), String>>();
        let view = view.to_string();
        std::thread::spawn(move || {
            let nslot = env_usize("FERRITE_SLOTS", 8);
            let maxpos = env_usize("FERRITE_MAXPOS", 32768);
            let mmax = env_usize("FERRITE_MMAX", 4096);
            let t0 = Instant::now();
            let mut m = match Model::load(&view).and_then(|mut m| { m.enable_batch(nslot, maxpos, mmax)?; Ok(m) }) {
                Ok(m) => m, Err(e) => { let _ = rtx.send(Err(e.to_string())); return; }
            };
            eprintln!("ferrite: model ready in {:.2} s (slots {nslot}, maxpos {maxpos}, rows/pass {mmax})", t0.elapsed().as_secs_f64());
            let _ = rtx.send(Ok(()));
            if let Err(e) = run(&mut m, rx, nslot, maxpos, mmax) { eprintln!("ferrite: engine loop died: {e}"); std::process::exit(1); }
        });
        rrx.recv().map_err(|e| e.to_string())??;
        Ok(BatchEngine { tx: Mutex::new(tx) })
    }
}

impl Engine for BatchEngine {
    fn generate(&self, r: &GenRequest, emit: &mut dyn FnMut(u32) -> bool) -> Result<GenStats, String> {
        let (otx, orx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let job = Job {
            r: GenRequest {
                prompt: r.prompt.clone(), max_tokens: r.max_tokens, temperature: r.temperature,
                stop_ids: r.stop_ids.clone(), top_p: r.top_p, top_k: r.top_k, seed: r.seed, think_end: r.think_end,
            },
            out: otx, cancel: cancel.clone(), t0: Instant::now(),
        };
        self.tx.lock().unwrap().send(job).map_err(|_| "engine stopped".to_string())?;
        let mut open = true;
        loop {
            match orx.recv() {
                Ok(Ev::Tok(t)) => { if open && !emit(t) { open = false; cancel.store(true, Ordering::Relaxed); } }
                Ok(Ev::Done(s)) => return Ok(s),
                Ok(Ev::Err(e)) => return Err(e),
                Err(_) => return Err("engine dropped the request".into()),
            }
        }
    }
}

fn xorshift(s: &mut u64) -> u64 { let mut x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; *s = x; x }
fn rand_f64(s: &mut u64) -> f64 { (xorshift(s) >> 11) as f64 / (1u64 << 53) as f64 }

/// Compute filtered (top_k + top_p + temperature) target probability distribution from sorted top-64 pairs.
fn target_dist_topk(tk: &[(u32, f32)], temp: f32, top_k: usize, top_p: f32) -> Vec<(u32, f64)> {
    let k = if top_k == 0 { tk.len() } else { top_k.min(tk.len()) };
    let mx = tk[0].1 as f64;
    let mut p: Vec<f64> = tk[..k].iter().map(|&(_, v)| ((v as f64 - mx) / temp as f64).exp()).collect();
    let z: f64 = p.iter().sum();
    for x in p.iter_mut() { *x /= z; }
    let mut keep = p.len();
    let mut c = 0.0;
    for (j, &x) in p.iter().enumerate() { c += x; if c >= top_p as f64 { keep = j + 1; break; } }
    let z2: f64 = p[..keep].iter().sum();
    (0..keep).map(|j| (tk[j].0, p[j] / z2)).collect()
}

/// Compute filtered (top_k + top_p + temperature) target probability distribution: Vec<(token_id, prob)>.
fn target_dist(lg: &[f32], temp: f32, top_k: usize, top_p: f32) -> Vec<(u32, f64)> {
    let k = if top_k == 0 { 64 } else { top_k.min(1024) };
    let mut idx: Vec<usize> = Vec::with_capacity(k + 1);
    for (i, &x) in lg.iter().enumerate() {
        if idx.len() < k {
            idx.push(i);
            let mut j = idx.len() - 1;
            while j > 0 && lg[idx[j - 1]] < lg[idx[j]] { idx.swap(j - 1, j); j -= 1; }
        } else if x > lg[idx[k - 1]] {
            idx[k - 1] = i;
            let mut j = k - 1;
            while j > 0 && lg[idx[j - 1]] < lg[idx[j]] { idx.swap(j - 1, j); j -= 1; }
        }
    }
    let mx = lg[idx[0]] as f64;
    let mut p: Vec<f64> = idx.iter().map(|&i| ((lg[i] as f64 - mx) / temp as f64).exp()).collect();
    let z: f64 = p.iter().sum();
    for x in p.iter_mut() { *x /= z; }
    let mut keep = p.len();
    let mut c = 0.0;
    for (j, &x) in p.iter().enumerate() { c += x; if c >= top_p as f64 { keep = j + 1; break; } }
    let z2: f64 = p[..keep].iter().sum();
    (0..keep).map(|j| (idx[j] as u32, p[j] / z2)).collect()
}

fn sample_from_dist(dist: &[(u32, f64)], rng: &mut u64) -> u32 {
    let u = rand_f64(rng);
    let mut c = 0.0;
    for &(id, pr) in dist { c += pr; if u < c { return id; } }
    dist.last().unwrap().0
}

fn sample(lg: &[f32], temp: f32, top_k: usize, top_p: f32, rng: &mut u64) -> u32 {
    let dist = target_dist(lg, temp, top_k, top_p);
    sample_from_dist(&dist, rng)
}

/// Exact lossless speculative rejection step for one draft token given target dist `p` and draft `(cands, q)`.
/// Returns Ok(tok) if accepted, or Err(resampled_tok) from residual norm(max(0, p - q)).
fn spec_reject_step(tok: u32, dist: &[(u32, f64)], cands: &[u32; DF_TOPK], q_probs: &[f32; DF_TOPK], rng: &mut u64) -> Result<u32, u32> {
    let p_tok = dist.iter().find(|&&(id, _)| id == tok).map(|&(_, pr)| pr).unwrap_or(0.0);
    let q_tok = cands.iter().position(|&id| id == tok).map(|i| q_probs[i] as f64).unwrap_or(0.0);
    if q_tok > 0.0 && rand_f64(rng) * q_tok <= p_tok {
        return Ok(tok);
    }
    let mut res: Vec<(u32, f64)> = Vec::with_capacity(dist.len());
    let mut sum = 0.0;
    for &(id, pr) in dist {
        let qi = cands.iter().position(|&cid| cid == id).map(|i| q_probs[i] as f64).unwrap_or(0.0);
        let r = (pr - qi).max(0.0);
        if r > 0.0 { res.push((id, r)); sum += r; }
    }
    if sum > 1e-12 {
        let u = rand_f64(rng) * sum;
        let mut c = 0.0;
        for &(id, r) in &res { c += r; if u < c { return Err(id); } }
        return Err(res.last().unwrap().0);
    }
    Err(sample_from_dist(dist, rng))
}

fn lookup(toks: &[u32], k: usize) -> Vec<u32> {
    if k == 0 { return vec![]; }
    let n = toks.len();
    for g in [4usize, 3, 2] {
        if n <= g { continue; }
        let suf = &toks[n - g..];
        let mut i = n - g;
        while i > 0 {
            i -= 1;
            if &toks[i..i + g] == suf {
                let st = i + g;
                let e = (st + k).min(n);
                if e > st { return toks[st..e].to_vec(); }
            }
        }
    }
    vec![]
}

#[inline]
fn gram4_key(t: &[u32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &x in t { h = (h ^ x as u64).wrapping_mul(0x100000001b3); }
    h
}
#[inline]
fn sam_prompt_push(map: &mut std::collections::HashMap<u64, [u32; 4]>, toks: &[u32], end: usize) {
    if end < 4 { return; }
    let k = gram4_key(&toks[end - 4..end]);
    let pos = end as u32;
    map.entry(k).and_modify(|e| { e[3] = e[2]; e[2] = e[1]; e[1] = e[0]; e[0] = pos; }).or_insert([pos, 0, 0, 0]);
}
#[inline]
fn sam_gen_push(map: &mut std::collections::HashMap<u64, [u32; 2]>, toks: &[u32], end: usize) {
    if end < 4 { return; }
    let k = gram4_key(&toks[end - 4..end]);
    let pos = end as u32;
    map.entry(k).and_modify(|e| { e[1] = e[0]; e[0] = pos; }).or_insert([pos, 0]);
}
/// Dual-SAM O(1) full-context suffix lookup (separate Prompt + Gen indices, adaptive horizon up to max_k = 120!).
fn dual_sam_lookup(
    pmap: &std::collections::HashMap<u64, [u32; 4]>,
    gmap: &std::collections::HashMap<u64, [u32; 2]>,
    toks: &[u32],
    plen: usize,
    max_k: usize,
    min_gram: usize,
    min_cont: usize,
    hot_edit: bool,
) -> Vec<u32> {
    let n = toks.len();
    if max_k == 0 || n < 4 + min_cont { return vec![]; }
    let k = gram4_key(&toks[n - 4..n]);
    let mut best_pos = 0usize;
    let mut best_ml = 0usize;
    let mut best_is_prompt = false;
    let mut check = |c: u32, is_prompt: bool| {
        let end = c as usize;
        let bound = if is_prompt { plen } else { n };
        if end < 4 || end + min_cont > bound || end >= n - min_cont { return; }
        if toks[end - 4..end] != toks[n - 4..n] { return; }
        let mut ml = 4usize;
        let lim = end.min(n).min(48);
        while ml < lim && toks[end - 1 - ml] == toks[n - 1 - ml] { ml += 1; }
        if ml > best_ml || (ml == best_ml && ((is_prompt && !best_is_prompt) || (is_prompt == best_is_prompt && end > best_pos))) {
            best_ml = ml;
            best_pos = end;
            best_is_prompt = is_prompt;
        }
    };
    if let Some(&cands) = pmap.get(&k) { for &c in &cands { if c != 0 { check(c, true); } } }
    if let Some(&cands) = gmap.get(&k) { for &c in &cands { if c != 0 { check(c, false); } } }
    if best_ml < min_gram || best_pos == 0 { return vec![]; }
    // Adaptive horizon: scales up to max_k (120) on strong verbatim match or hot edit-mode re-lock!
    let cap = if best_ml >= 10 || (hot_edit && best_is_prompt && best_ml >= 5) {
        max_k
    } else if best_ml >= 7 {
        max_k.min(64)
    } else if best_ml >= 5 {
        max_k.min(32)
    } else {
        max_k.min(16)
    };
    let lim = if best_is_prompt { plen } else { n.saturating_sub(best_ml) };
    let e = (best_pos + cap).min(lim);
    if e >= best_pos + min_cont { toks[best_pos..e].to_vec() } else { vec![] }
}
/// Marginal-gain prefix tree pruning: nodes in DraftTree are in descending p_reach order, so any prefix [0..k]
/// is a valid connected optimal k-node subtree. Buckets k into {4, 6, 8, 10, 12} to keep CUDA graph cache tiny!
fn prune_tree(tr: &mut DraftTree, tau: f32, min_n: usize) {
    if tau <= 0.0 || tr.n <= min_n { return; }
    let mut keep = min_n.min(tr.n);
    for u in keep..tr.n {
        if tr.q[u] >= tau { keep = u + 1; } else { break; }
    }
    // Round up to even bucket {4, 6, 8, 10, 12, 14, 16} so CUDA graphs stay hot
    let bucket = ((keep + 1) & !1).min(tr.n).max(min_n.min(tr.n));
    tr.n = bucket;
}
#[inline]
fn tok_in_sub(t: u32, hi: u32) -> bool { hi > 0 && (t < hi || (t >= 248044 && t < 248044 + 64)) }

fn lookup_strict(toks: &[u32], k: usize, min_gram: usize, min_cont: usize) -> Vec<u32> {
    if k == 0 { return vec![]; }
    let n = toks.len();
    for g in (min_gram..=6).rev() {
        if n <= g + min_cont { continue; }
        let suf = &toks[n - g..];
        let mut i = n - g;
        let lim = n.saturating_sub(g + 8192);
        while i > lim {
            i -= 1;
            if &toks[i..i + g] == suf {
                let st = i + g;
                let e = (st + k).min(n - g);
                if e >= st + min_cont { return toks[st..e].to_vec(); }
            }
        }
    }
    vec![]
}

fn run(m: &mut Model, rx: Receiver<Job>, nslot: usize, maxpos: usize, mmax: usize) -> Result<(), Box<dyn std::error::Error>> {
    let spec_mode = std::env::var("FERRITE_SPEC").unwrap_or_else(|_| if m.has_dflash() { "dflash2".into() } else { String::new() });
    let use_df = spec_mode == "dflash2" && m.has_dflash();
    let use_mtp = !use_df && spec_mode == "mtp" && m.has_mtp();
    let spec = use_df || use_mtp || spec_mode == "ngram";
    let use_pld = use_df && std::env::var("FERRITE_PLD").map(|v| v != "0").unwrap_or(true);
    let adaptive_df = use_df && std::env::var("FERRITE_DF_ADAPTIVE").map(|v| v != "0").unwrap_or(true);
    let pld_k = env_usize("FERRITE_PLD_K", 248);
    let pld_n = env_usize("FERRITE_PLD_N", 4);
    let surv_tau: f32 = std::env::var("FERRITE_DF_SURV_TAU").ok().and_then(|x| x.parse().ok()).unwrap_or(0.06);
    let use_tree = use_df && std::env::var("FERRITE_TREE").map(|v| v != "0").unwrap_or(true);
    let tree_b_greedy = env_usize("FERRITE_TREE_B", 10).clamp(2, TREE_MAX);
    let tree_b_sampled = env_usize("FERRITE_TREE_B_SAMPLED", 10).clamp(2, TREE_MAX);
    let tree_b_high = env_usize("FERRITE_TREE_B_HIGH", 14).clamp(2, TREE_MAX);
    let tree_ema_thresh: f32 = std::env::var("FERRITE_TREE_EMA").ok().and_then(|x| x.parse().ok()).unwrap_or(99.0);
    let c8_b = env_usize("FERRITE_DF_C8_B", 6);
    let c8_tau: f32 = std::env::var("FERRITE_DF_C8_TAU").ok().and_then(|x| x.parse().ok()).unwrap_or(surv_tau);
    let c64_b = env_usize("FERRITE_DF_C64_B", 6);
    let tree_tau_g: f32 = std::env::var("FERRITE_TREE_TAU_G").ok().and_then(|x| x.parse().ok()).unwrap_or(0.0);
    let tree_tau_s: f32 = std::env::var("FERRITE_TREE_TAU_S").ok().and_then(|x| x.parse().ok()).unwrap_or(0.0);
    let sub_hi = m.dflash_sub_hi();
    // Thinking-loop guard: when the reasoning repeats itself verbatim (period >= 8 tokens, >= 3 copies and >= FERRITE_THINK_GUARD_MIN
    // tokens), forbid the token that would continue the cycle; from the third detection on, close the thinking block instead.
    let think_guard = std::env::var("FERRITE_THINK_GUARD").map(|v| v != "0").unwrap_or(false);
    let guard_min = env_usize("FERRITE_THINK_GUARD_MIN", 96);
    let mut nguard = (0u64, 0u64);
    let pld_sampled = use_pld && std::env::var("FERRITE_PLD_SAMPLED").map(|v| v != "0").unwrap_or(true);
    let pld_min_ema = std::env::var("FERRITE_PLD_MIN_EMA").ok().and_then(|x| x.parse::<f32>().ok()).unwrap_or(2.0);
    let conf = std::env::var("FERRITE_MTP_CONF").ok().and_then(|x| x.parse::<f32>().ok()).unwrap_or(0.6);
    let spec_k = if use_df { m.dflash_block_size().saturating_sub(1).max(if use_pld { pld_k } else { 0 }) } else { env_usize("FERRITE_SPEC_K", 6) };
    let spec_rows = env_usize("FERRITE_SPEC_ROWS", if nslot >= 32 { 512 } else { 256 });
    eprintln!("ferrite: spec {} (k {spec_k}, row budget {spec_rows}, pld={use_pld}, adaptive={adaptive_df}, tree={use_tree}[g={tree_b_greedy},s={tree_b_sampled}])", if use_df { "dflash2" } else if use_mtp { "mtp" } else if spec { "ngram" } else { "off" });
    let mut slots: Vec<Option<Seq>> = (0..nslot).map(|_| None).collect();
    let prefix = std::env::var("FERRITE_PREFIX").map(|v| v != "0").unwrap_or(true);
    let verify = spec || prefix;
    let mut cached: Vec<Option<Vec<u32>>> = vec![None; nslot];
    let mut used = vec![0u64; nslot]; let mut tick = 0u64; let (mut nhit, mut nhit_tok) = (0u64, 0u64);
    eprintln!("ferrite: prefix cache {}", if prefix { "on" } else { "off" });
    let mut queue: std::collections::VecDeque<Job> = Default::default();
    let lprof = std::env::var("FERRITE_LOOP_PROF").is_ok();
    let mut lp = [0.0f64; 6]; let mut lpn = 0u64; let mut lprows = 0u64; let mut lpld = [0u64; 3];
    let mut npass = 0u64; let mut nrows = 0u64; let mut nemit = 0u64; let mut tpass = 0.0f64; let mut tlog = Instant::now();
    loop {
        if slots.iter().all(|s| s.is_none()) && queue.is_empty() {
            match rx.recv() { Ok(j) => queue.push_back(j), Err(_) => return Ok(()) }
        }
        while let Ok(j) = rx.try_recv() { queue.push_back(j); }
        while slots.iter().any(|s| s.is_none()) {
            let Some(job) = queue.pop_front() else { break };
            if job.r.prompt.is_empty() || job.r.prompt.len() >= maxpos {
                let _ = job.out.send(Ev::Err(format!("prompt of {} tokens (limit {})", job.r.prompt.len(), maxpos - 1)));
                continue;
            }
            let p = &job.r.prompt;
            let mut best: Option<(usize, usize)> = None;
            if prefix {
                for si in 0..nslot {
                    if slots[si].is_some() { continue; }
                    if let Some(c) = &cached[si] {
                        if c.len() >= 16 && c.len() < p.len() && &p[..c.len()] == &c[..] && best.map(|b| c.len() > b.1).unwrap_or(true) {
                            best = Some((si, c.len()));
                        }
                    }
                }
            }
            let (si, hit) = match best { Some(b) => b, None => ((0..nslot).filter(|&i| slots[i].is_none()).min_by_key(|&i| used[i]).unwrap(), 0) };
            tick += 1; used[si] = tick;
            if hit > 0 { m.snapshot_slot(si, false)?; nhit += 1; nhit_tok += hit as u64; } else { m.reset_slot(si)?; cached[si] = None; }
            let seed = job.r.seed.unwrap_or(0x9E3779B97F4A7C15 ^ (job.t0.elapsed().as_nanos() as u64) ^ ((si as u64) << 32)) | 1;
            let toks = job.r.prompt.clone();
            let in_think0 = job.r.think_end.is_some();
            let mut sam_prompt = std::collections::HashMap::with_capacity(toks.len().min(65536));
            if use_pld {
                for end in 4..=toks.len() { sam_prompt_push(&mut sam_prompt, &toks, end); }
            }
            let n_sub_p = toks.iter().filter(|&&t| tok_in_sub(t, sub_hi)).count();
            let in_sub_vocab = sub_hi > 0 && n_sub_p * 10 >= toks.len() * 9;
            slots[si] = Some(Seq {
                drafts: vec![], df_cands: vec![], df_q: vec![], job, next: hit, pos: hit, last: 0, ngen: 0,
                t_first: None, rng: seed, rounds: 0, toks, drafted: 0, accepted: 0, cached: hit,
                acc_ema: 4.5, is_pld: false, pld_ema: 2.5, pld_cool: 0, pld_back: 16,
                in_think: in_think0, grams: Default::default(), guard_act: None, guard_hits: 0,
                sam_prompt, sam_gen: Default::default(), pld_last_acc: 0, in_sub_vocab, draft_tree: None,
            });
        }
        for s in slots.iter_mut() { if s.as_ref().map(|q| q.job.cancel.load(Ordering::Relaxed)).unwrap_or(false) { *s = None; } }
        let mut rows: Vec<Row> = vec![];
        let mut plan_b0: Vec<usize> = vec![];
        let mut plan: Vec<(usize, Vec<u32>, bool)> = vec![];
        let live_dec = (0..nslot).filter(|&si| slots[si].as_ref().map(|q| q.next >= q.job.r.prompt.len()).unwrap_or(false)).count();
        let has_pre = (0..nslot).any(|si| slots[si].as_ref().map(|q| q.next < q.job.r.prompt.len()).unwrap_or(false));
        // Single-stream DDTree + TreeWY fast path (0-TV Optimal Deterministic Tree Coupling for temp > 0, bit-exact greedy for temp == 0)
        if use_tree && live_dec == 1 && !has_pre {
            if let Some(si) = (0..nslot).find(|&s| slots[s].as_ref().map(|q| q.next >= q.job.r.prompt.len() && q.draft_tree.is_some() && q.guard_act.is_none()).unwrap_or(false)) {
                let tr = slots[si].as_mut().unwrap().draft_tree.take().unwrap();
                let pos0 = slots[si].as_ref().unwrap().pos;
                if pos0 + tr.n < maxpos {
                    let temp = slots[si].as_ref().unwrap().job.r.temperature;
                    let top_k = slots[si].as_ref().unwrap().job.r.top_k;
                    let top_p = slots[si].as_ref().unwrap().job.r.top_p;
                    let is_g = temp <= 1e-5;
                    m.set_want_topk(!is_g && top_k <= 64);
                    let tp = Instant::now();
                    let am = m.forward_tree(si, pos0, &tr)?;
                    let dt = tp.elapsed().as_secs_f64();
                    npass += 1; nrows += tr.n as u64; tpass += dt;
                    lp[0] += dt; lpn += 1; lprows += tr.n as u64;
                    let mut tl = Instant::now();
                    let q = slots[si].as_mut().unwrap();
                    let mut path = vec![0usize];
                    let mut emit = vec![];
                    let mut u = 0usize;
                    if is_g {
                        let hmt = m.head_margin_thresh();
                        loop {
                            let tok = if m.head_margin(u) < hmt {
                                let _ = m.exact_head_range(u, 1)?;
                                m.head_amax(u)
                            } else {
                                am[u]
                            };
                            emit.push(tok);
                            if q.ngen + emit.len() >= q.job.r.max_tokens || q.job.r.stop_ids.contains(&tok) || pos0 + emit.len() + 1 >= maxpos {
                                break;
                            }
                            if let Some(v) = ((u + 1)..tr.n).find(|&c| tr.par[c] == u as i32 && tr.toks[c] == tok) {
                                path.push(v);
                                u = v;
                            } else {
                                break;
                            }
                        }
                    } else {
                        // 0-TV Optimal Deterministic Tree Coupling:
                        // Partition [0,1) into intervals for node u's distinct children first, then remaining vocab tokens.
                        // Accept prob at node u = sum_{v in ch(u)} p_target(tok[v]) (information-theoretic optimum, exact 0-TV!).
                        let use_gpu_tk = top_k <= 64;
                        loop {
                            let dist = if use_gpu_tk {
                                let tk = m.topk64_of(u, top_k)?;
                                target_dist_topk(&tk, temp, top_k, top_p)
                            } else {
                                let lg = m.logits_of(u)?;
                                target_dist(&lg, temp, top_k, top_p)
                            };
                            let u_rand = rand_f64(&mut q.rng);
                            let mut cum = 0.0f64;
                            let mut matched: Option<(usize, u32)> = None;
                            let mut ch_toks = [0u32; TREE_MAX];
                            let mut n_ch = 0usize;
                            for c in (u + 1)..tr.n {
                                if tr.par[c] == u as i32 {
                                    let ct = tr.toks[c];
                                    if ch_toks[..n_ch].contains(&ct) { continue; }
                                    ch_toks[n_ch] = ct;
                                    n_ch += 1;
                                    if let Some(&(_, pr)) = dist.iter().find(|&&(id, _)| id == ct) {
                                        cum += pr;
                                        if matched.is_none() && u_rand < cum {
                                            matched = Some((c, ct));
                                            break;
                                        }
                                    }
                                }
                            }
                            if let Some((v, tok)) = matched {
                                emit.push(tok);
                                if q.ngen + emit.len() >= q.job.r.max_tokens || q.job.r.stop_ids.contains(&tok) || pos0 + emit.len() + 1 >= maxpos {
                                    break;
                                }
                                path.push(v);
                                u = v;
                            } else {
                                let mut chosen = dist.last().unwrap().0;
                                for &(id, pr) in &dist {
                                    if ch_toks[..n_ch].contains(&id) { continue; }
                                    chosen = id;
                                    cum += pr;
                                    if u_rand < cum { break; }
                                }
                                emit.push(chosen);
                                break;
                            }
                        }
                    }
                    q.drafted += (tr.n - 1) as u64;
                    let n_acc = emit.len().saturating_sub(1);
                    q.accepted += n_acc as u64;
                    q.acc_ema = 0.65 * q.acc_ema + 0.35 * (n_acc as f32);
                    nemit += emit.len() as u64;
                    if q.t_first.is_none() { q.t_first = Some(Instant::now()); }
                    q.rounds += 1;
                    let mut fin = false;
                    for (ei, &t) in emit.iter().enumerate() {
                        q.ngen += 1;
                        let stop = q.job.r.stop_ids.contains(&t);
                        let sent = q.job.out.send(Ev::Tok(t)).is_ok();
                        q.toks.push(t);
                        if use_pld { sam_gen_push(&mut q.sam_gen, &q.toks, q.toks.len()); }
                        if q.in_sub_vocab && !tok_in_sub(t, sub_hi) { q.in_sub_vocab = false; }
                        q.last = t;
                        if q.in_think {
                            if Some(t) == q.job.r.think_end { q.in_think = false; }
                            else if think_guard {
                                let n = q.toks.len(); let g0 = q.job.r.prompt.len();
                                if n >= g0 + 8 {
                                    let mut hsh = 0xcbf29ce484222325u64;
                                    for &x in &q.toks[n - 8..] { hsh = (hsh ^ x as u64).wrapping_mul(0x100000001b3); }
                                    if let Some(prev) = q.grams.insert(hsh, (n - 1) as u32) {
                                        let p = n - 1 - prev as usize;
                                        let need = (2 * p).max(guard_min);
                                        if p >= 8 && ei + 1 == emit.len() && n >= g0 + need + p {
                                            let mut l = 0usize;
                                            while l < need && q.toks[n - 1 - l] == q.toks[n - 1 - l - p] { l += 1; }
                                            if l >= need {
                                                q.guard_hits += 1;
                                                q.guard_act = Some(match (q.guard_hits >= 3, q.job.r.think_end) {
                                                    (true, Some(te)) => { nguard.1 += 1; GuardAct::Force(te) }
                                                    _ => { nguard.0 += 1; GuardAct::Ban(q.toks[n - p]) }
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        q.pos += 1;
                        if stop || !sent || q.ngen >= q.job.r.max_tokens || q.pos + 1 >= maxpos || q.job.cancel.load(Ordering::Relaxed) { fin = true; break; }
                    }
                    let any_fin = fin;
                    if fin {
                        let tf = q.t_first.unwrap();
                        let st = GenStats { prefill_s: (tf - q.job.t0).as_secs_f64(), decode_s: tf.elapsed().as_secs_f64(), rounds: q.rounds, drafted: q.drafted, accepted: q.accepted, cached: q.cached as u64 };
                        let _ = q.job.out.send(Ev::Done(st));
                        slots[si] = None;
                    }
                    lp[1] += tl.elapsed().as_secs_f64(); tl = Instant::now();
                    let df_items: Vec<(i32, i32, i32)> = path.iter().enumerate().map(|(j, &node)| (node as i32, (pos0 + j) as i32, si as i32)).collect();
                    if !df_items.is_empty() { m.dflash_absorb(&df_items)?; }
                    lp[2] += tl.elapsed().as_secs_f64(); tl = Instant::now();
                    m.commit_tree(si, pos0, &path, &tr.toks)?;
                    lp[3] += tl.elapsed().as_secs_f64(); tl = Instant::now();
                    // Draft next round for slot si (check PLD first, else DDTree)
                    if let Some(q) = slots[si].as_mut() {
                        q.drafts.clear(); q.df_cands.clear(); q.df_q.clear(); q.is_pld = false; q.draft_tree = None;
                        if q.guard_act.is_none() {
                            let is_g = q.job.r.temperature <= 1e-5;
                            let bsz = m.dflash_block_size();
                            let pld_budget = pld_k.min(spec_rows.saturating_sub(1));
                            if !is_g && q.pld_cool > 0 { q.pld_cool -= 1; }
                            let mut did_pld = false;
                            if (is_g || (pld_sampled && q.pld_cool == 0)) && use_pld && pld_budget >= 4 {
                                let room = q.job.r.max_tokens.saturating_sub(q.ngen + 1).min(maxpos.saturating_sub(q.pos + 2));
                                let pl = dual_sam_lookup(&q.sam_prompt, &q.sam_gen, &q.toks, q.job.r.prompt.len(), pld_budget.min(room), pld_n, 4, q.pld_last_acc >= 12);
                                if !pl.is_empty() {
                                    if !is_g {
                                        for &t in &pl {
                                            let mut c = [0u32; DF_TOPK]; let mut qq = [0f32; DF_TOPK];
                                            c[0] = t; qq[0] = 1.0;
                                            q.df_cands.push(c); q.df_q.push(qq);
                                        }
                                    }
                                    q.drafts = pl;
                                    q.is_pld = true;
                                    did_pld = true;
                                }
                            }
                            if !did_pld && q.pos + bsz < maxpos {
                                let use_sub = sub_hi > 0 && q.in_sub_vocab;
                                let want_tree = !is_g || q.acc_ema < tree_ema_thresh;
                                let tb_use = if is_g { tree_b_greedy } else if q.job.r.temperature > 0.75 { tree_b_high } else { tree_b_sampled };
                                if want_tree && q.pos + tb_use < maxpos {
                                    let req = [(si, q.pos, q.last, q.job.r.temperature, is_g, q.job.r.top_p)];
                                    let trees = m.dflash_draft_tree(&req, bsz, tb_use, use_sub)?;
                                    if let Some(mut tr) = trees.into_iter().next() {
                                        prune_tree(&mut tr, if is_g { tree_tau_g } else { tree_tau_s }, if is_g { 4 } else { 6 });
                                        q.draft_tree = Some(tr);
                                    }
                                } else {
                                    let req = [(si, q.pos, q.last, q.job.r.temperature, is_g, q.job.r.top_p)];
                                    let out = m.dflash_draft(&req, &[], bsz, use_sub)?;
                                    if let Some((dt, dc, dq)) = out.into_iter().next() {
                                        q.drafts = dt; q.df_cands = dc; q.df_q = dq;
                                    }
                                }
                            }
                        }
                    }
                    lp[4] += tl.elapsed().as_secs_f64();
                    if lprof && any_fin {
                        let n = lpn.max(1) as f64;
                        eprintln!("ferrite: loop-prof {lpn} passes, {:.2} rows/pass, ms/pass: fwd {:.2} accept {:.2} absorb {:.2} commit {:.2} draft {:.2}", lprows as f64 / n, lp[0] * 1e3 / n, lp[1] * 1e3 / n, lp[2] * 1e3 / n, lp[3] * 1e3 / n, lp[4] * 1e3 / n);
                        lp = [0.0; 6]; lpn = 0; lprows = 0; lpld = [0; 3];
                    }
                    continue;
                }
            }
        }
        // Clear stale draft_tree if we are falling back to batched linear pass
        for s in slots.iter_mut().flatten() { s.draft_tree = None; }
        let kcap = if spec && live_dec > 0 { spec_k.min((spec_rows / live_dec).saturating_sub(1)) } else { 0 };
        for si in 0..nslot {
            if let Some(q) = &slots[si] {
                if q.next >= q.job.r.prompt.len() {
                    let room = q.job.r.max_tokens.saturating_sub(q.ngen + 1).min(maxpos.saturating_sub(q.pos + 2));
                    let d = if kcap == 0 { vec![] }
                            else if use_df {
                                    let eff_k = if adaptive_df && !q.is_pld {
                                        if live_dec == 1 && kcap >= 7 {
                                            if q.acc_ema < 2.2 { 3 } else if q.acc_ema < 3.4 { 5 } else { kcap }
                                        } else if live_dec > 16 {
                                            kcap.min(c64_b.saturating_sub(1))
                                        } else if live_dec >= 6 {
                                            kcap.min(c8_b.saturating_sub(1))
                                        } else {
                                            kcap
                                        }
                                    } else {
                                        kcap
                                    };
                                q.drafts.iter().take(eff_k.min(room)).cloned().collect()
                            }
                            else if q.job.r.temperature > 1e-5 { vec![] }
                            else if use_mtp { q.drafts.iter().take(kcap.min(room)).cloned().collect() }
                            else { lookup(&q.toks, kcap.min(room)) };
                    plan_b0.push(rows.len());
                    rows.push(Row { slot: si, tok: q.last, pos: q.pos, logits: true });
                    for (i, &t) in d.iter().enumerate() { rows.push(Row { slot: si, tok: t, pos: q.pos + 1 + i, logits: true }); }
                    plan.push((si, d, true));
                }
            }
        }
        let vcap = m.bat.as_ref().unwrap().vcap;
        let has_dec = plan.iter().any(|p| p.2);
        let row_lim = if has_dec { vcap } else { mmax };
        let mut prompt_segs: Vec<(usize, usize, bool)> = vec![];
        let mut pseg_b0: Vec<usize> = vec![];
        let mut order: Vec<usize> = (0..nslot).filter(|&si| slots[si].as_ref().map(|q| q.next < q.job.r.prompt.len()).unwrap_or(false)).collect();
        order.sort_by_key(|&si| slots[si].as_ref().unwrap().job.t0);
        for si in order {
            let eff_lim = if prefix && prompt_segs.iter().any(|p| p.2) { vcap } else { row_lim };
            if rows.len() >= eff_lim { break; }
            let q = slots[si].as_mut().unwrap();
            let n = q.job.r.prompt.len();
            let rem = n - q.next;
            let room = eff_lim - rows.len();
            let mut take = rem.min(room);
            if prefix && !has_dec && q.next + take == n && rows.len() + take > vcap {
                take = take.saturating_sub(1);
                if take == 0 { continue; }
            }
            for p in q.next..q.next + take { rows.push(Row { slot: si, tok: q.job.r.prompt[p], pos: p, logits: p + 1 == n }); }
            if q.next + take == n { plan.push((si, vec![], false)); plan_b0.push(rows.len() - 1); }
            pseg_b0.push(rows.len() - take);
            prompt_segs.push((si, take, q.next + take == n));
            q.next += take; q.pos = q.next;
        }
        if rows.is_empty() { continue; }
        let need_verify = verify && (plan.iter().any(|p| p.2) || (prefix && prompt_segs.iter().any(|p| p.2)));
        m.set_want_topk(plan.iter().any(|p| slots[p.0].as_ref().map(|q| q.job.r.temperature > 1e-5 && q.job.r.top_k <= 64).unwrap_or(false)));
        let tp = Instant::now();
        let _res = m.forward_v(&rows, need_verify)?;
        let dt = tp.elapsed().as_secs_f64();
        npass += 1; nrows += rows.len() as u64; tpass += dt;
        lp[0] += dt; lpn += 1; lprows += rows.len() as u64; let mut tl = Instant::now();
        let mut any_fin = false;
        let mut keep: Vec<(usize, usize)> = vec![];
        let mut ri = 0usize;
        let mut absorb: Vec<(usize, usize, Vec<u32>)> = vec![];
        let mut df_items: Vec<(i32, i32, i32)> = vec![];
        for (pi, (si, d, is_dec)) in plan.into_iter().enumerate() {
            let nlog = if is_dec { 1 + d.len() } else { 1 };
            let base = ri; ri += nlog;
            let q = slots[si].as_mut().unwrap();
            let mut emit: Vec<u32> = vec![];
            if let (Some(act), true) = (q.guard_act.take(), d.is_empty()) {
                emit.push(match act {
                    GuardAct::Force(t) => t,
                    GuardAct::Ban(b) => {
                        let tk: Vec<(u32, f32)> = m.topk64_of(base, 0)?.into_iter().filter(|x| x.0 != b).collect();
                        if q.job.r.temperature <= 1e-5 { tk[0].0 }
                        else { sample_from_dist(&target_dist_topk(&tk, q.job.r.temperature, q.job.r.top_k, q.job.r.top_p), &mut q.rng) }
                    }
                });
            } else if q.job.r.temperature <= 1e-5 {
                let hmt = m.head_margin_thresh();
                let mut n = 0;
                while n < d.len() {
                    if m.head_margin(base + n) < hmt {
                        let _ = m.exact_head_range(base + n, (d.len() + 1) - n)?;
                    }
                    let tok = m.head_amax(base + n);
                    emit.push(tok);
                    if tok != d[n] { break; }
                    n += 1;
                }
                if n == d.len() {
                    if m.head_margin(base + n) < hmt {
                        let _ = m.exact_head_range(base + n, 1)?;
                    }
                    emit.push(m.head_amax(base + n));
                }
                q.drafted += d.len() as u64; q.accepted += n as u64;
                if is_dec && q.is_pld { q.pld_last_acc = n; }
                if is_dec && !d.is_empty() && !q.is_pld {
                    let obs = if n == d.len() && d.len() < kcap { n as f32 + 1.5 } else { n as f32 };
                    q.acc_ema = 0.65 * q.acc_ema + 0.35 * obs;
                }
            } else if use_df && is_dec && !d.is_empty() && q.df_cands.len() >= d.len() {
                let mut n_acc = 0usize;
                let mut rejected = false;
                let use_gpu_tk = q.job.r.top_k <= 64;
                for e in 0..d.len() {
                    let dist = if use_gpu_tk {
                        let tk = m.topk64_of(base + e, q.job.r.top_k)?;
                        target_dist_topk(&tk, q.job.r.temperature, q.job.r.top_k, q.job.r.top_p)
                    } else {
                        let lg = m.logits_of(base + e)?;
                        target_dist(&lg, q.job.r.temperature, q.job.r.top_k, q.job.r.top_p)
                    };
                    match spec_reject_step(d[e], &dist, &q.df_cands[e], &q.df_q[e], &mut q.rng) {
                        Ok(tok) => { emit.push(tok); n_acc += 1; }
                        Err(tok) => { emit.push(tok); rejected = true; break; }
                    }
                }
                if !rejected {
                    let dist = if use_gpu_tk {
                        let tk = m.topk64_of(base + d.len(), q.job.r.top_k)?;
                        target_dist_topk(&tk, q.job.r.temperature, q.job.r.top_k, q.job.r.top_p)
                    } else {
                        let lg = m.logits_of(base + d.len())?;
                        target_dist(&lg, q.job.r.temperature, q.job.r.top_k, q.job.r.top_p)
                    };
                    emit.push(sample_from_dist(&dist, &mut q.rng));
                }
                q.drafted += d.len() as u64; q.accepted += n_acc as u64;
                if !q.is_pld {
                    let obs = if n_acc == d.len() && d.len() < kcap { n_acc as f32 + 1.5 } else { n_acc as f32 };
                    q.acc_ema = 0.65 * q.acc_ema + 0.35 * obs;
                } else {
                    q.pld_last_acc = n_acc;
                    lpld[0] += 1; lpld[1] += d.len() as u64; lpld[2] += n_acc as u64;
                    // A lookup round skips the draft pass but verifies more rows, so it has to land ~2 accepted tokens to beat a
                    // drafted round; when it stops paying, back off exponentially (reset by the next round that copies well).
                    q.pld_ema = 0.6 * q.pld_ema + 0.4 * n_acc as f32;
                    if n_acc >= 4 { q.pld_back = 16; }
                    if q.pld_ema < pld_min_ema { q.pld_cool = q.pld_back; q.pld_back = (q.pld_back * 2).min(256); q.pld_ema = 2.5; }
                }
            } else {
                let dist = if q.job.r.top_k <= 64 {
                    let tk = m.topk64_of(base, q.job.r.top_k)?;
                    target_dist_topk(&tk, q.job.r.temperature, q.job.r.top_k, q.job.r.top_p)
                } else {
                    let lg = m.logits_of(base)?;
                    target_dist(&lg, q.job.r.temperature, q.job.r.top_k, q.job.r.top_p)
                };
                emit.push(sample_from_dist(&dist, &mut q.rng));
            }
            if is_dec {
                keep.push((si, emit.len()));
                if use_mtp { absorb.push((si, plan_b0[pi], emit.clone())); }
                if use_df {
                    for i in 0..emit.len() {
                        let ridx = plan_b0[pi] + i;
                        df_items.push((ridx as i32, rows[ridx].pos as i32, si as i32));
                    }
                }
            } else if use_mtp {
                absorb.push((si, plan_b0[pi], vec![emit[0]]));
            }
            nemit += emit.len() as u64;
            if q.t_first.is_none() { q.t_first = Some(Instant::now()); }
            q.rounds += 1;
            let mut fin = false;
            for (ei, &t) in emit.iter().enumerate() {
                q.ngen += 1;
                let stop = q.job.r.stop_ids.contains(&t);
                let sent = q.job.out.send(Ev::Tok(t)).is_ok();
                q.toks.push(t);
                if use_pld { sam_gen_push(&mut q.sam_gen, &q.toks, q.toks.len()); }
                if q.in_sub_vocab && !tok_in_sub(t, sub_hi) { q.in_sub_vocab = false; }
                q.last = t;
                if q.in_think {
                    if Some(t) == q.job.r.think_end { q.in_think = false; }
                    else if think_guard {
                        let n = q.toks.len(); let g0 = q.job.r.prompt.len();
                        if n >= g0 + 8 {
                            let mut hsh = 0xcbf29ce484222325u64;
                            for &x in &q.toks[n - 8..] { hsh = (hsh ^ x as u64).wrapping_mul(0x100000001b3); }
                            if let Some(prev) = q.grams.insert(hsh, (n - 1) as u32) {
                                let p = n - 1 - prev as usize;
                                let need = (2 * p).max(guard_min);
                                if p >= 8 && ei + 1 == emit.len() && n >= g0 + need + p {
                                    let mut l = 0usize;
                                    while l < need && q.toks[n - 1 - l] == q.toks[n - 1 - l - p] { l += 1; }
                                    if l >= need {
                                        q.guard_hits += 1;
                                        q.guard_act = Some(match (q.guard_hits >= 3, q.job.r.think_end) {
                                            (true, Some(te)) => { nguard.1 += 1; GuardAct::Force(te) }
                                            _ => { nguard.0 += 1; GuardAct::Ban(q.toks[n - p]) }
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
                if is_dec || ei > 0 { q.pos += 1; }
                if stop || !sent || q.ngen >= q.job.r.max_tokens || q.pos + 1 >= maxpos || q.job.cancel.load(Ordering::Relaxed) { fin = true; break; }
            }
            if fin {
                let tf = q.t_first.unwrap();
                let st = GenStats { prefill_s: (tf - q.job.t0).as_secs_f64(), decode_s: tf.elapsed().as_secs_f64(), rounds: q.rounds, drafted: q.drafted, accepted: q.accepted, cached: q.cached as u64 };
                let _ = q.job.out.send(Ev::Done(st));
                any_fin = true;
                slots[si] = None;
            }
        }
        lp[1] += tl.elapsed().as_secs_f64(); tl = Instant::now();
        if use_df {
            for (k, &(si, take, _)) in prompt_segs.iter().enumerate() {
                let b0 = pseg_b0[k];
                let plen = slots[si].as_ref().map(|q| q.job.r.prompt.len()).unwrap_or(0);
                let min_pos = plen.saturating_sub(2048);
                for i in 0..take {
                    let pos = rows[b0 + i].pos;
                    if pos >= min_pos {
                        df_items.push(((b0 + i) as i32, pos as i32, si as i32));
                    }
                }
            }
            if !df_items.is_empty() { m.dflash_absorb(&df_items)?; }
        }
        lp[2] += tl.elapsed().as_secs_f64(); tl = Instant::now();
        if use_mtp {
            for (k, &(si, take, ends)) in prompt_segs.iter().enumerate() {
                let Some(q) = &slots[si] else { continue };
                let b0 = pseg_b0[k];
                let p0 = rows[b0].pos;
                let n_inner = if ends { take - 1 } else { take };
                if n_inner > 0 { absorb.push((si, b0, (0..n_inner).map(|i| q.job.r.prompt[p0 + 1 + i]).collect())); }
            }
            absorb.retain(|a| slots[a.0].is_some());
            absorb.sort_by_key(|a| (a.0, a.1));
            let mut idx: Vec<i32> = vec![]; let mut mrows: Vec<Row> = vec![];
            for (j, (si, b0, toks)) in absorb.iter().enumerate() {
                let last_of_slot = absorb.get(j + 1).map(|x| x.0 != *si).unwrap_or(true);
                let decoding = slots[*si].as_ref().map(|q| q.next >= q.job.r.prompt.len() && q.job.r.temperature <= 1e-5).unwrap_or(false);
                for (i, &t) in toks.iter().enumerate() {
                    idx.push((b0 + i) as i32);
                    mrows.push(Row { slot: *si, tok: t, pos: rows[b0 + i].pos, logits: last_of_slot && decoding && i + 1 == toks.len() });
                }
            }
            if !mrows.is_empty() {
                m.stash_streams(&idx)?;
                let mut out = m.mtp_forward(&mrows)?;
                for q in slots.iter_mut().flatten() { q.drafts.clear(); }
                let mut chain: Vec<(usize, usize)> = vec![];
                for &(r, d, p) in &out { let si = mrows[r].slot; slots[si].as_mut().unwrap().drafts.push(d); if p >= conf { chain.push((si, r)); } }
                let kc = spec_k.min(if live_dec > 0 { (spec_rows / live_dec.max(1)).saturating_sub(1) } else { spec_k });
                for j in 1..kc {
                    chain.retain(|&(si, _)| { let q = slots[si].as_ref().unwrap(); q.drafts.len() < q.job.r.max_tokens.saturating_sub(q.ngen) });
                    if chain.is_empty() { break; }
                    let idx: Vec<i32> = chain.iter().map(|c| c.1 as i32).collect();
                    m.stash_streams(&idx)?;
                    let crow: Vec<Row> = chain.iter().map(|&(si, _)| { let q = slots[si].as_ref().unwrap(); Row { slot: si, tok: q.drafts[j - 1], pos: q.pos + j - 1, logits: true } }).collect();
                    if crow.iter().any(|r| r.pos + 2 >= maxpos) { break; }
                    out = m.mtp_forward(&crow)?;
                    let mut nc = vec![];
                    for &(r, d, p) in &out {
                        let si = crow[r].slot;
                        if p >= conf { slots[si].as_mut().unwrap().drafts.push(d); nc.push((si, r)); }
                    }
                    chain = nc;
                }
            }
        }
        if need_verify {
            let mut parts: Vec<(usize, usize, usize)> = keep.iter().map(|&(s, n)| (s, 0, n)).collect();
            for &(si, take, ends) in &prompt_segs { parts.push((si, 0, if ends && prefix { take - 1 } else { take })); }
            m.commit_rows(&parts)?;
            if prefix {
                let fin: Vec<(usize, usize, usize)> = prompt_segs.iter().filter(|x| x.2).map(|&(si, take, _)| (si, take - 1, 1)).collect();
                for &(si, _, _) in &fin {
                    m.snapshot_slot(si, true)?;
                    let pr = match &slots[si] { Some(q) => q.job.r.prompt.clone(), None => vec![] };
                    cached[si] = if pr.len() > 1 { Some(pr[..pr.len() - 1].to_vec()) } else { None };
                }
                m.commit_rows(&fin)?;
            }
            m.finish_commit();
        }
        lp[3] += tl.elapsed().as_secs_f64(); tl = Instant::now();
        if use_df {
            let live_after = (0..nslot).filter(|&si| slots[si].as_ref().map(|q| q.next >= q.job.r.prompt.len()).unwrap_or(false)).count().max(1);
            let bsz = if adaptive_df && live_after > 16 { m.dflash_block_size().min(c64_b) }
                      else if adaptive_df && live_after >= 6 { m.dflash_block_size().min(c8_b) }
                      else { m.dflash_block_size() };
            let npred = bsz - 1;
            let mut df_reqs = vec![];
            let mut unifs = vec![];
            let pld_budget = pld_k.min((spec_rows / live_after).saturating_sub(1));
            for si in 0..nslot {
                if let Some(q) = slots[si].as_mut() {
                    q.drafts.clear(); q.df_cands.clear(); q.df_q.clear(); q.is_pld = false; q.draft_tree = None;
                    if q.guard_act.is_some() { continue; }
                    if q.next >= q.job.r.prompt.len() && q.pos + bsz < maxpos {
                        let is_g = q.job.r.temperature <= 1e-5;
                        if !is_g && q.pld_cool > 0 { q.pld_cool -= 1; }
                        if (is_g || (pld_sampled && q.pld_cool == 0)) && use_pld && pld_budget >= 4 {
                            let room = q.job.r.max_tokens.saturating_sub(q.ngen + 1).min(maxpos.saturating_sub(q.pos + 2));
                            let pl = dual_sam_lookup(&q.sam_prompt, &q.sam_gen, &q.toks, q.job.r.prompt.len(), pld_budget.min(room), pld_n, 4, q.pld_last_acc >= 12);
                            if !pl.is_empty() {
                                if !is_g {
                                    // Deterministic proposal: q = one-hot on the looked-up token, so the exact rejection test
                                    // accepts it with probability p(token) and otherwise resamples from p with that token removed.
                                    for &t in &pl {
                                        let mut c = [0u32; DF_TOPK]; let mut qq = [0f32; DF_TOPK];
                                        c[0] = t; qq[0] = 1.0;
                                        q.df_cands.push(c); q.df_q.push(qq);
                                    }
                                }
                                q.drafts = pl;
                                q.is_pld = true;
                                continue;
                            }
                        }
                        df_reqs.push((si, q.pos, q.last, q.job.r.temperature, is_g, q.job.r.top_p));
                        for _ in 0..npred { unifs.push(rand_f64(&mut q.rng) as f32); }
                    }
                }
            }
            let has_pre_after = (0..nslot).any(|si| slots[si].as_ref().map(|q| q.next < q.job.r.prompt.len()).unwrap_or(false));
            let single_tree_ok = use_tree && df_reqs.len() == 1 && live_after == 1 && !has_pre_after && {
                let (si, _, _, _, is_g, _) = df_reqs[0];
                !is_g || slots[si].as_ref().map(|q| q.acc_ema < tree_ema_thresh).unwrap_or(false)
            };
            if single_tree_ok {
                let (si, pos, last, temp, is_g, top_p) = df_reqs[0];
                let tb = if is_g { tree_b_greedy } else if temp > 0.75 { tree_b_high } else { tree_b_sampled };
                if pos + tb < maxpos {
                    let use_sub = sub_hi > 0 && slots[si].as_ref().map(|q| q.in_sub_vocab).unwrap_or(false);
                    let trees = m.dflash_draft_tree(&[(si, pos, last, temp, is_g, top_p)], bsz, tb, use_sub)?;
                    if let Some(mut tr) = trees.into_iter().next() {
                        prune_tree(&mut tr, if is_g { tree_tau_g } else { tree_tau_s }, if is_g { 4 } else { 6 });
                        if let Some(q) = slots[si].as_mut() { q.draft_tree = Some(tr); }
                    }
                }
            } else if !df_reqs.is_empty() {
                let n_sub = df_reqs.iter().filter(|&&(si, _, _, _, _, _)| slots[si].as_ref().map(|q| q.in_sub_vocab).unwrap_or(false)).count();
                let use_sub = sub_hi > 0 && if df_reqs.len() >= 8 { n_sub * 10 >= df_reqs.len() * 8 } else { n_sub == df_reqs.len() };
                let out = m.dflash_draft(&df_reqs, &unifs, bsz, use_sub)?;
                let tau_eff = if live_after > 16 { 0.0 } else if live_after >= 6 { c8_tau } else { surv_tau };
                let min_keep = if live_after > 16 { 2usize } else { 3usize };
                for ((si, _, _, _, is_g, _), (mut dt, mut dc, mut dq)) in df_reqs.into_iter().zip(out) {
                    if let Some(q) = slots[si].as_mut() {
                        if tau_eff > 0.0 && dt.len() > min_keep {
                            let mut surv = 1.0f32;
                            let mut keep = dt.len();
                            for j in 0..dt.len() {
                                if j >= min_keep && surv < tau_eff { keep = j; break; }
                                let pj = if is_g {
                                    dq.get(j).map(|a| a[0]).unwrap_or(1.0)
                                } else {
                                    dc.get(j).and_then(|c| c.iter().position(|&id| id == dt[j])).map(|ci| dq[j][ci]).unwrap_or(0.5)
                                };
                                surv *= pj;
                            }
                            dt.truncate(keep);
                            if !dc.is_empty() { dc.truncate(keep); }
                            dq.truncate(keep);
                        }
                        q.drafts = dt;
                        q.df_cands = dc;
                        q.df_q = dq;
                    }
                }
            }
        }
        lp[4] += tl.elapsed().as_secs_f64();
        if lprof && any_fin {
            let n = lpn.max(1) as f64;
            eprintln!("ferrite: loop-prof {lpn} passes, {:.2} rows/pass, ms/pass: fwd {:.2} accept {:.2} absorb {:.2} commit {:.2} draft {:.2}", lprows as f64 / n, lp[0] * 1e3 / n, lp[1] * 1e3 / n, lp[2] * 1e3 / n, lp[3] * 1e3 / n, lp[4] * 1e3 / n);
            eprintln!("ferrite: loop-prof sampled lookup rounds {} drafted {} accepted {}", lpld[0], lpld[1], lpld[2]);
            lp = [0.0; 6]; lpn = 0; lprows = 0; lpld = [0; 3];
        }
        if tlog.elapsed().as_secs_f64() > 30.0 {
            let live = slots.iter().filter(|s| s.is_some()).count();
            eprintln!("ferrite: prefix hits {nhit} ({nhit_tok} tokens)");
            eprintln!("ferrite: {npass} passes, {nrows} rows, {nemit} tokens out ({:.0} tok/s), {:.1} ms/pass, {:.0} rows/s, live {live}, queued {}, rows past 2051 {}",
                      nemit as f64 / tlog.elapsed().as_secs_f64(), tpass * 1e3 / npass.max(1) as f64, nrows as f64 / tpass.max(1e-9), queue.len(), m.bat.as_ref().unwrap().long_rows);
            if let Some(r) = m.prof_report() { eprintln!("ferrite: {r}"); }
            if think_guard { eprintln!("ferrite: thinking-loop guard: {} cycle breaks, {} forced </think>", nguard.0, nguard.1); }
            if let Some((c, g, sm)) = m.head2_stats() { eprintln!("ferrite: screened head: {c} passes, {g} greedy-margin fallbacks, {sm} sampling-margin fallbacks"); }
            tlog = Instant::now(); npass = 0; nrows = 0; nemit = 0; tpass = 0.0;
        }
    }
}
