//! Continuous-batching scheduler with unified token budget, prefix caching, MTP, and native CUDA-graphed DFlash2
//! (both greedy and exact lossless rejection sampling for temperature > 0).
use crate::dflash::{DraftTree, DF_TOPK, TREE_MAX};
use crate::model::{Model, Row};
use crate::server::{Engine, GenRequest, GenStats, ScoreOut};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Instant;

enum Ev { Tok(u32), Done(GenStats), Err(String) }
struct Job { r: GenRequest, out: Sender<Ev>, cancel: Arc<AtomicBool>, t0: Instant,
             /// Set for a prompt-scoring request (`Engine::score`): the result goes here instead of token events.
             score_out: Option<Sender<Result<ScoreOut, String>>> }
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
    /// Exponential moving average of tokens outside DFlash2's compact active sub-vocabulary (<0.15 uses sub-vocab; 100% 0-TV lossless)
    sub_miss_ema: f32,
    /// Pending DDTree draft tree for single-stream TreeWY verification
    draft_tree: Option<DraftTree>,
    /// FERRITE_LOOP_PROF: per-request round statistics by draft source, and the time spent producing the pending draft.
    prof: Box<ReqProf>,
    pend_ms: f64,
    rid: u64,
    /// FERRITE_REPLAY (measurement only): reference output of this prompt; the greedy target token is taken from it, so
    /// every draft strategy is timed on the same token stream.
    forced: Option<Vec<u32>>,
    ctl: Box<Ctl>,
}
// ---------------------------------------------------------------------------------------------------------------------
// Payoff controller (FERRITE_CTL, single greedy stream). Every round it picks the draft source and the draft length that
// maximise expected tokens per millisecond: expected tokens come from the request's own acceptance-by-position record
// (a survival curve per source, with forgetting), pass time from a table of measured verify-pass times by row count.
// It only shapes drafts; acceptance is still decided by the target's verify rows, so the output is unchanged by it.
// ---------------------------------------------------------------------------------------------------------------------
const CT_MAXR: usize = 66;
/// Measured verify-pass time by row count ([0] short context, [1] rows past the QSA threshold), shared by all requests.
struct Costs { ms: [[f32; CT_MAXR]; 2], n: [[u32; CT_MAXR]; 2], ratio: [f32; 2], tree_ms: [f32; 2], tree_n: [u32; 2] }
impl Costs {
    fn new() -> Costs { Costs { ms: [[0.0; CT_MAXR]; 2], n: [[0; CT_MAXR]; 2], ratio: [1.0; 2], tree_ms: [27.0, 29.0], tree_n: [0; 2] } }
    /// Prior (ms): single-stream verify pass on GB10 by row count, measured with `test-rowdep` (note the step at 7 rows, where
    /// the kernel families hand over, at 17 and 32 rows); each row count is replaced by this server's own timings as passes run.
    fn prior(long: bool, m: usize) -> f32 {
        const T: [f32; 9] = [12.35, 12.35, 14.25, 15.80, 17.25, 18.80, 20.15, 21.10, 22.05];
        let x = m as f32;
        let b = if m <= 8 { T[m] } else if m <= 16 { 27.0 + 1.05 * (x - 9.0) } else if m < 32 { 35.0 + 1.20 * (x - 17.0) } else { 52.0 + 0.85 * (x - 32.0) };
        if long { b + 1.5 } else { b }
    }
    fn get(&self, long: bool, m: usize) -> f32 {
        let (l, m) = (long as usize, m.clamp(1, CT_MAXR - 1));
        if self.n[l][m] >= 2 { self.ms[l][m] } else { Costs::prior(long, m) * self.ratio[l] }
    }
    fn put(&mut self, long: bool, m: usize, ms: f32) {
        let (l, m) = (long as usize, m.clamp(1, CT_MAXR - 1));
        self.n[l][m] += 1;
        // The first pass of a shape pays its CUDA-graph capture: not a sample of the steady cost.
        if self.n[l][m] == 1 { return; }
        if self.n[l][m] == 2 { self.ms[l][m] = ms.min(Costs::prior(long, m) * self.ratio[l] * 1.25); } else {
            // Track the steady cost: follow faster passes quickly, slower ones slowly. A row count has several graph variants,
            // each captured once (slow), and an occasional fallback head; neither may scare the planner off a shape.
            let d = ms - self.ms[l][m];
            self.ms[l][m] += if d < 0.0 { 0.4 * d } else { 0.04 * d.min(0.5 * self.ms[l][m]) };
        }
        self.ratio[l] += 0.05 * ((self.ms[l][m] / Costs::prior(long, m)).clamp(0.5, 2.0) - self.ratio[l]);
    }
}
const CTL_CH: usize = 8;
const CTL_PL: usize = 16;
#[derive(Clone)]
struct Ctl {
    /// Drafter chain: draft positions reached / accepted, by the drafter's own confidence in the token (10 buckets, decayed).
    ch_risk: [f32; 10], ch_acc: [f32; 10],
    /// Fresh lookups, by match strength (suffix shorter than 8 tokens / at least 8): same record for positions 0..15.
    pl_risk: [[f32; CTL_PL]; 2], pl_acc: [[f32; CTL_PL]; 2],
    /// Running tokens and milliseconds per round of the two drafter shapes (0 chain, 1 tree).
    tok_e: [f32; 2], ms_e: [f32; 2], nr: [u32; 2],
    draft_ms: f32,
    /// Draft length of the last lookup when it was accepted in full (the copy run is alive), else 0.
    streak_k: usize,
    pld_skip: u32,
    /// What the pending draft is: 0 chain, 1 tree, 2 lookup, 255 none; its length; fresh-lookup bucket (or 9 = streak).
    cur_src: u8, cur_k: usize, cur_bucket: usize,
    probe_left: u32, since_probe: u32, prefer_tree: bool,
    made: bool,
    /// Copy runs: draft positions reached / accepted in lookup rounds that continued a fully accepted lookup.
    st_risk: f32, st_acc: f32,
    /// Unverified tail of the last drafter block (tokens and the drafter's probabilities). `left[0]` is the token the block
    /// predicted right after the verified part: if the target emits exactly that token, the rest is still a draft for the
    /// new position and can be verified without another drafter call.
    left: Vec<u32>, left_q: Vec<[f32; DF_TOPK]>, left_ok: bool,
    n_left: u32,
}
impl Ctl {
    fn new() -> Ctl {
        Ctl { ch_risk: [0.0; 10], ch_acc: [0.0; 10], pl_risk: [[0.0; CTL_PL]; 2], pl_acc: [[0.0; CTL_PL]; 2],
              tok_e: [0.0; 2], ms_e: [0.0; 2], nr: [0; 2], draft_ms: 2.6, streak_k: 0, pld_skip: 0, cur_src: 255, cur_k: 0, cur_bucket: 0,
              probe_left: 0, since_probe: 0, prefer_tree: false, made: false,
              st_risk: 0.0, st_acc: 0.0, left: vec![], left_q: vec![], left_ok: false, n_left: 0 }
    }
    /// Probability that the target accepts a drafted token the drafter gave probability `conf`: this request's record,
    /// shrunk towards the calibration measured over the six benchmark workloads.
    #[inline] fn ch_h(&self, conf: f32) -> f32 {
        const G: [f32; 10] = [0.10, 0.14, 0.22, 0.28, 0.34, 0.44, 0.58, 0.63, 0.77, 0.96];
        let b = ((conf * 10.0) as usize).min(9);
        (self.ch_acc[b] + 6.0 * G[b]) / (self.ch_risk[b] + 6.0)
    }
    /// Fresh lookup, chance that draft position k is accepted once reached: the first token has its own record, the later
    /// ones share one (a copy that survives its first token tends to run on), so short probes still inform long drafts.
    #[inline] fn pl_h(&self, b: usize, k: usize) -> f32 {
        if k == 0 {
            let p0 = if b == 1 { 0.75 } else { 0.6 };
            return (self.pl_acc[b][0] + 2.0 * p0) / (self.pl_risk[b][0] + 2.0);
        }
        let (a, r) = (self.pl_acc[b][1..].iter().sum::<f32>(), self.pl_risk[b][1..].iter().sum::<f32>());
        (a + 4.0 * 0.85) / (r + 4.0)
    }
    /// Best length for this chain draft and its expected tokens per ms: argmax over K of
    /// (1 + sum_{j<=K} prod_{i<j} P(accept | conf_i)) / (pass(K+1) + draft).
    fn best_chain(&self, costs: &Costs, long: bool, conf: &[f32], draft_ms: f32) -> (usize, f32) {
        let (mut best, mut e, mut surv) = ((0usize, 0.0f32), 1.0f32, 1.0f32);
        for k in 1..=conf.len() {
            surv *= self.ch_h(conf[k - 1]); e += surv;
            let r = e / (costs.get(long, k + 1) + draft_ms + 0.3);
            if r > best.1 { best = (k, r); }
        }
        best
    }
    #[inline] fn hs(&self) -> f32 { (self.st_acc + 0.93 * 20.0) / (self.st_risk + 20.0) }
    /// Same for a fresh lookup of match-strength bucket `b`, over a few row counts. A lookup accepted in full is followed by
    /// longer ones (the copy run), so the payoff counts up to two such follow-on rounds, weighted by the chance to get there.
    fn best_lookup(&self, costs: &Costs, long: bool, b: usize, avail: usize, cap: usize) -> (usize, f32) {
        let (mut best, mut e, mut surv, mut k) = ((0usize, 0.0f32), 1.0f32, 1.0f32, 0usize);
        let hs = self.hs().min(0.995);
        for &kc in &[3usize, 5, 7, 11, 15] {
            let kc = kc.min(avail);
            if kc <= k { break; }
            while k < kc { surv *= self.pl_h(b, k); e += surv; k += 1; }
            let (mut tok, mut ms, mut p, mut kk) = (e, costs.get(long, k + 1) + 0.3, surv, k);
            if k == kc && avail > k {
                for _ in 0..2 {
                    let k2 = (2 * kk + 1).min(cap);
                    if k2 <= kk { break; }
                    let all = hs.powi(k2 as i32);
                    tok += p * (1.0 + hs * (1.0 - all) / (1.0 - hs)); ms += p * (costs.get(long, k2 + 1) + 0.3);
                    p *= all; kk = k2;
                }
            }
            let r = tok / ms;
            if r > best.1 { best = (k, r); }
        }
        best
    }
    /// Record a verify round of the pending draft: `n` accepted of `k`, `rows` rows, forward `ms`, `emitted` tokens.
    fn update(&mut self, costs: &mut Costs, long: bool, rows: usize, ms: f32, n: usize, emitted: usize, dms: f32, conf: &[f32], bonus: Option<u32>) {
        if !self.made { self.left_ok = false; return; }
        self.made = false;
        let k = self.cur_k;
        // The unverified tail survives only if the whole verified part was accepted and the target's next token is the block's.
        self.left_ok = self.cur_src == 0 && n >= k && self.left.len() >= 2 && bonus == Some(self.left[0]);
        match self.cur_src {
            0 => {
                costs.put(long, rows, ms);
                for x in self.ch_risk.iter_mut().chain(self.ch_acc.iter_mut()) { *x *= 0.985; }
                for j in 0..k.min(n + 1).min(conf.len()) {
                    let b = ((conf[j] * 10.0) as usize).min(9);
                    self.ch_risk[b] += 1.0; if j < n { self.ch_acc[b] += 1.0; }
                }
            }
            1 => { let l = long as usize; costs.tree_n[l] += 1; if costs.tree_n[l] > 1 { costs.tree_ms[l] += 0.15 * (ms.min(costs.tree_ms[l] * 1.5) - costs.tree_ms[l]); } }
            2 => {
                costs.put(long, rows, ms);
                if self.cur_bucket < 2 {
                    let b = self.cur_bucket;
                    for x in self.pl_risk[b].iter_mut().chain(self.pl_acc[b].iter_mut()) { *x *= 0.95; }
                    for j in 0..k.min(n + 1).min(CTL_PL) { self.pl_risk[b][j] += 1.0; if j < n { self.pl_acc[b][j] += 1.0; } }
                } else {
                    self.st_risk = 0.98 * self.st_risk + k.min(n + 1) as f32; self.st_acc = 0.98 * self.st_acc + n as f32;
                }
                self.streak_k = if n >= k && k > 0 { k } else { 0 };
            }
            _ => {}
        }
        if self.cur_src < 2 {
            let s = self.cur_src as usize;
            let a = if self.nr[s] < 4 { 0.35 } else { 0.12 };
            if self.nr[s] == 0 { self.tok_e[s] = emitted as f32; self.ms_e[s] = ms + dms; }
            else { self.tok_e[s] += a * (emitted as f32 - self.tok_e[s]); self.ms_e[s] += a * (ms + dms - self.ms_e[s]); }
            self.nr[s] += 1;
            self.draft_ms += 0.1 * (dms.min(8.0) - self.draft_ms);
        }
        self.cur_src = 255;
    }
    fn rate(&self, s: usize) -> f32 { if self.nr[s] == 0 { 0.0 } else { self.tok_e[s] / self.ms_e[s].max(1.0) } }
}
struct CtlCfg { use_pld: bool, pld_sampled: bool, use_tree: bool, pld_cap: usize, pld_n: usize, maxpos: usize, sub_hi: u32, tree_b: usize, tree_b_s: usize, tree_b_h: usize, sampled_b: usize, tree_tau: f32, tree_tau_s: f32, probe_every: u32, probe_len: u32, gate: f32, reuse: bool, reuse_gate: f32, debug: bool, tree_ab: bool }
/// Draft the next round of a single stream (greedy or sampled) under the payoff controller.
fn ctl_draft(q: &mut Seq, m: &mut Model, costs: &Costs, c: &CtlCfg, si: usize) -> Result<(), Box<dyn std::error::Error>> {
    q.drafts.clear(); q.df_cands.clear(); q.df_q.clear(); q.is_pld = false; q.draft_tree = None;
    q.ctl.made = false; q.ctl.cur_src = 255;
    if q.guard_act.is_some() { return Ok(()); }
    let is_g = q.job.r.temperature <= 1e-5;
    let bsz = m.dflash_block_size();
    if q.pos + bsz >= c.maxpos { return Ok(()); }
    let long = q.pos + 1 > 2051;
    let room = q.job.r.max_tokens.saturating_sub(q.ngen + 1).min(c.maxpos.saturating_sub(q.pos + 2));
    // Greedy tree only below QSA threshold; sampled tree always uses 0-TV optimal deterministic tree coupling!
    let tree_ok = if !is_g { true } else { (c.use_tree || (c.tree_ab && q.job.r.seed.map(|x| x % 4 == 3).unwrap_or(false))) && q.pos + TREE_MAX + 4 < 2048 };
    // What a drafted round is worth here (tokens per ms): the running record of this request, a neutral prior before it exists.
    let alt = if !is_g {
        if q.ctl.nr[1] >= 4 { q.ctl.rate(1) } else { 0.18 }
    } else if tree_ok && q.ctl.prefer_tree && q.ctl.nr[1] >= 4 { q.ctl.rate(1) } else if q.ctl.nr[0] >= 4 { q.ctl.rate(0) } else { 0.14 };
    if c.use_pld && (is_g || c.pld_sampled) && c.pld_cap >= 4 && room >= 4 {
        let streak = q.ctl.streak_k;
        let want = if streak > 0 { (2 * streak + 1).min(c.pld_cap) } else { 15.min(c.pld_cap) };
        let want = if want > 15 && want + 1 >= c.pld_cap { c.pld_cap } else { want };
        let (mut pl, ml) = dual_sam_lookup_ml(&q.sam_prompt, &q.sam_gen, &q.toks, q.job.r.prompt.len(), want.min(room), c.pld_n, 4, streak > 0 || q.pld_last_acc >= 12);
        if !pl.is_empty() {
            let (k, bucket, go) = if streak > 0 { (pl.len(), 9usize, true) } else {
                let b = (ml >= 8) as usize;
                let (k, r) = q.ctl.best_lookup(costs, long, b, pl.len(), c.pld_cap);
                let skip_lim = if is_g { 8 } else { 24 };
                (k, b, r >= c.gate * alt || q.ctl.pld_skip >= skip_lim)
            };
            if go && k > 0 {
                pl.truncate(k);
                q.ctl.pld_skip = 0;
                q.ctl.cur_src = 2; q.ctl.cur_k = k; q.ctl.cur_bucket = bucket; q.ctl.made = true;
                if c.debug { eprintln!("ctl: lookup k={k} ml={ml} streak={streak} bucket={bucket}"); }
                if !is_g {
                    for &t in &pl {
                        let mut ca = [0u32; DF_TOPK]; let mut qq = [0f32; DF_TOPK];
                        ca[0] = t; qq[0] = 1.0;
                        q.df_cands.push(ca); q.df_q.push(qq);
                    }
                }
                q.drafts = pl; q.is_pld = true;
                q.ctl.left.clear(); q.ctl.left_q.clear(); q.ctl.left_ok = false;
                return Ok(());
            }
            q.ctl.pld_skip += 1;
        }
    }
    q.ctl.streak_k = 0;
    // Free round (greedy only): reuse aligned tail of previous block when worth it.
    if is_g && c.reuse && q.ctl.left_ok && q.ctl.left.len() >= 2 {
        let conf: Vec<f32> = q.ctl.left_q[1..].iter().map(|a| a[0]).collect();
        let (k, r) = q.ctl.best_chain(costs, long, &conf, 0.0);
        if k > 0 && r >= c.reuse_gate * alt && k <= room.max(1) {
            let toks: Vec<u32> = q.ctl.left[1..1 + k].to_vec();
            let qs: Vec<[f32; DF_TOPK]> = q.ctl.left_q[1..1 + k].to_vec();
            q.ctl.left.drain(..1 + k); q.ctl.left_q.drain(..1 + k);
            q.ctl.left_ok = false; q.ctl.n_left += 1;
            q.ctl.cur_src = 0; q.ctl.cur_k = k; q.ctl.made = true;
            if c.debug { eprintln!("ctl: reuse k={k} rate {r:.3} alt {alt:.3}"); }
            q.drafts = toks; q.df_q = qs;
            return Ok(());
        }
    }
    q.ctl.left.clear(); q.ctl.left_q.clear(); q.ctl.left_ok = false;
    let use_sub = c.sub_hi > 0 && q.sub_miss_ema < 0.15;
    if !is_g {
        // Sampled single-stream: adaptive DFlash2 block depth (up to sampled_b=12) + 0-TV optimal deterministic tree coupling!
        let bsz_s = if q.acc_ema < 2.0 { bsz.min(8) } else { bsz.max(c.sampled_b).min(TREE_MAX) };
        let bsz_s = bsz_s.min(c.maxpos.saturating_sub(q.pos + 1)).max(2);
        let tb_base = if q.job.r.temperature > 0.75 { c.tree_b_h } else { c.tree_b_s };
        let tb = if q.acc_ema < 1.8 { tb_base.min(6) } else if q.acc_ema < 2.6 { tb_base.min(10) } else { tb_base };
        let tb = tb.min(c.maxpos.saturating_sub(q.pos + 1)).max(2);
        let req = [(si, q.pos, q.last, q.job.r.temperature, false, q.job.r.top_p)];
        if let Some(mut tr) = m.dflash_draft_tree(&req, bsz_s, tb, use_sub)?.into_iter().next() {
            prune_tree(&mut tr, c.tree_tau_s, 6);
            q.ctl.cur_src = 1; q.ctl.cur_k = tr.n - 1; q.ctl.made = true;
            q.draft_tree = Some(tr);
        }
        return Ok(());
    }
    // Greedy drafter shape: chain or tree by running tokens per ms, the other one re-probed every `probe_every` rounds.
    let use_tree = tree_ok && {
        let ctl = &mut q.ctl;
        if ctl.nr[0] < 6 { false } else if ctl.nr[1] < 6 { true } else {
            if ctl.probe_left > 0 { ctl.probe_left -= 1; !ctl.prefer_tree } else {
                ctl.prefer_tree = ctl.rate(1) > ctl.rate(0);
                ctl.since_probe += 1;
                if ctl.since_probe >= c.probe_every { ctl.since_probe = 0; ctl.probe_left = c.probe_len; }
                ctl.prefer_tree
            }
        }
    };
    let req = [(si, q.pos, q.last, q.job.r.temperature, true, q.job.r.top_p)];
    if use_tree {
        let tb = if q.acc_ema < 1.8 { c.tree_b.min(6) } else if q.acc_ema < 2.6 { c.tree_b.min(8) } else { c.tree_b };
        if let Some(mut tr) = m.dflash_draft_tree(&req, bsz.min(8), tb, use_sub)?.into_iter().next() {
            prune_tree(&mut tr, c.tree_tau, 4);
            q.ctl.cur_src = 1; q.ctl.cur_k = tr.n - 1; q.ctl.made = true;
            q.draft_tree = Some(tr);
        }
    } else {
        let bsz_g = bsz.min(c.maxpos.saturating_sub(q.pos + 1)).max(2);
        let unifs: Vec<f32> = (0..bsz_g - 1).map(|_| rand_f64(&mut q.rng) as f32).collect();
        if let Some((mut dt, _dc, mut dq)) = m.dflash_draft(&req, &unifs, bsz_g, use_sub)?.into_iter().next() {
            let conf: Vec<f32> = dq.iter().take(dt.len()).map(|a| a[0]).collect();
            let (ck, _) = q.ctl.best_chain(costs, long, &conf, q.ctl.draft_ms);
            let k = ck.min(dt.len()).min(room.max(1));
            if c.reuse && k < dt.len() { q.ctl.left = dt[k..].to_vec(); q.ctl.left_q = dq[k..dt.len()].to_vec(); }
            dt.truncate(k); dq.truncate(k);
            q.ctl.cur_src = 0; q.ctl.cur_k = k; q.ctl.made = k > 0;
            q.drafts = dt; q.df_q = dq;
        }
    }
    Ok(())
}
const SRC_NAMES: [&str; 4] = ["chain", "tree", "lookup", "plain"];
const ROW_EDGES: [usize; 8] = [4, 8, 12, 16, 24, 32, 48, usize::MAX];
#[derive(Default, Clone)]
struct SrcProf { rounds: u64, rows: u64, drafted: u64, ms: f64, draft_ms: f64, toks: u64, acc: [u32; 12], rowms: [(u32, f64); 8] }
#[derive(Default, Clone)]
struct ReqProf { s: [SrcProf; 4] }
fn acc_bucket(n: usize) -> usize { if n < 8 { n } else if n < 16 { 8 } else if n < 32 { 9 } else if n < 64 { 10 } else { 11 } }
/// One verify round of one request: `src` 0 chain / 1 tree / 2 lookup / 3 no draft, `rows` in the pass, `ms` forward time,
/// `nacc` accepted draft tokens of `ndraft`, `nemit` tokens emitted.
fn prof_round(q: &mut Seq, src: usize, rows: usize, ms: f64, nacc: usize, ndraft: usize, nemit: usize) {
    let p = &mut q.prof.s[src];
    p.rounds += 1; p.rows += rows as u64; p.drafted += ndraft as u64; p.ms += ms; p.draft_ms += q.pend_ms; p.toks += nemit as u64;
    p.acc[acc_bucket(nacc)] += 1;
    let b = ROW_EDGES.iter().position(|&e| rows <= e).unwrap();
    p.rowms[b].0 += 1; p.rowms[b].1 += ms;
    q.pend_ms = 0.0;
}
fn prof_print(q: &Seq) {
    let (mut tt, mut tm) = (0u64, 0.0f64);
    for (i, p) in q.prof.s.iter().enumerate() {
        if p.rounds == 0 { continue; }
        let n = p.rounds as f64;
        tt += p.toks; tm += p.ms + p.draft_ms;
        let rm: Vec<String> = p.rowms.iter().enumerate().filter(|x| x.1.0 > 0).map(|(b, x)| format!("<={}:{}x{:.1}", if ROW_EDGES[b] == usize::MAX { 999 } else { ROW_EDGES[b] }, x.0, x.1 * 1e3 / x.0 as f64)).collect();
        eprintln!("ferrite: req {} prompt {} {:6}: {} rounds, {:.1} rows/pass, fwd {:.2} ms + draft {:.2} ms, {:.2} tok/round ({} of {} drafts), {:.0} tok/s | acc 0..7,8+,16+,32+,64+ {:?} | rows:n x ms {}",
            q.rid, q.job.r.prompt.len(), SRC_NAMES[i], p.rounds, p.rows as f64 / n, p.ms * 1e3 / n, p.draft_ms * 1e3 / n, p.toks as f64 / n,
            p.toks.saturating_sub(p.rounds), p.drafted, p.toks as f64 / (p.ms + p.draft_ms).max(1e-9), p.acc, rm.join(" "));
    }
    eprintln!("ferrite: req {} total {} tok in {:.0} ms of fwd+draft = {:.1} tok/s (draft-free reuse rounds {})", q.rid, tt, tm * 1e3, tt as f64 / tm.max(1e-9), q.ctl.n_left);
}
fn dump_round(w: &mut Option<std::io::BufWriter<std::fs::File>>, rid: u64, src: usize, g0: usize, rows: usize, ms: f64, dms: f64, d: &[u32], am: &[u32], qv: &[f32], par: &[i32], emit: &[u32], t2: &[(u32, f32, u32, f32)]) {
    use std::io::Write;
    if let Some(f) = w {
        let _ = writeln!(f, "{{\"rid\":{rid},\"src\":{src},\"g0\":{g0},\"rows\":{rows},\"ms\":{:.3},\"dms\":{:.3},\"d\":{:?},\"am\":{:?},\"q\":{:?},\"par\":{:?},\"emit\":{:?},\"t2\":{:?}}}", ms * 1e3, dms * 1e3, d, am, qv, par, emit, t2);
    }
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
                stop_ids: r.stop_ids.clone(), top_p: r.top_p, top_k: r.top_k, seed: r.seed, think_end: r.think_end, salt: r.salt,
            },
            out: otx, cancel: cancel.clone(), t0: Instant::now(), score_out: None,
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
    fn score(&self, r: &GenRequest) -> Result<ScoreOut, String> {
        let (otx, _orx) = channel();
        let (stx, srx) = channel();
        let job = Job { r: r.clone(), out: otx, cancel: Arc::new(AtomicBool::new(false)), t0: Instant::now(), score_out: Some(stx) };
        self.tx.lock().unwrap().send(job).map_err(|_| "engine stopped".to_string())?;
        srx.recv().map_err(|_| "engine dropped the request".to_string())?
    }
}

/// Prompt scoring on slot `si` (outside the batch schedule; other slots keep their state): prefill the prompt in passes of
/// `mmax` rows exactly as the server's prefill does, score every row's final hidden state with the full-precision head, then
/// decode `max_tokens` tokens one row per pass (no drafts), each with its exact log-probability.
fn score_job(m: &mut Model, si: usize, r: &GenRequest, mmax: usize, maxpos: usize, cancel: &AtomicBool) -> Result<ScoreOut, Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let p = &r.prompt;
    let n = p.len();
    if n == 0 { return Err("empty prompt".into()); }
    if n >= maxpos { return Err(format!("prompt of {n} tokens (limit {})", maxpos - 1).into()); }
    m.reset_slot(si)?;
    // prompt scoring reads every row's final hidden state: no FERRITE_PF_TAIL skip anywhere in this job
    m.keep_final = true;
    let res = score_job_inner(m, si, r, mmax, maxpos, cancel, t0, n);
    m.keep_final = false;
    res
}

fn score_job_inner(m: &mut Model, si: usize, r: &GenRequest, mmax: usize, maxpos: usize, cancel: &AtomicBool, t0: Instant, n: usize) -> Result<ScoreOut, Box<dyn std::error::Error>> {
    let p = &r.prompt;
    let vcap = m.bat.as_ref().unwrap().vcap;
    let mut out = ScoreOut { prompt: Vec::with_capacity(n), ..Default::default() };
    let mut cur = None;
    let mut cur_row = 0usize;
    for c0 in (0..n).step_by(mmax) {
        let c1 = (c0 + mmax).min(n);
        let rows: Vec<Row> = (c0..c1).map(|q| Row { slot: si, tok: p[q], pos: q, logits: false }).collect();
        m.forward_v(&rows, false)?;
        let tg: Vec<i32> = (c0..c1).map(|q| if q + 1 < n { p[q + 1] as i32 } else { -1 }).collect();
        let sc = m.score_rows(0, &tg)?;
        for (i, x) in sc.into_iter().enumerate() {
            if c0 + i + 1 < n { out.prompt.push((x.lp, x.top, x.top_lp)); } else { cur = Some(x); cur_row = i % vcap; }
        }
    }
    out.prefill_s = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let budget = r.max_tokens.min(maxpos - n - 1);
    let mut rng = r.seed.unwrap_or(0x9E3779B97F4A7C15 ^ (t0.elapsed().as_nanos() as u64)) | 1;
    let mut cur = cur.unwrap();
    out.finish = "length";
    while out.gen.len() < budget {
        let (tok, lp) = if r.temperature <= 1e-5 { (cur.top, cur.top_lp) } else {
            let lg = m.score_logits(cur_row)?;
            let t = sample(&lg, r.temperature, r.top_k, r.top_p, &mut rng);
            (t, lg[t as usize] - cur.lse)
        };
        out.gen.push((tok, lp, cur.top, cur.top_lp));
        if r.stop_ids.contains(&tok) { out.finish = "stop"; break; }
        if out.gen.len() >= budget || cancel.load(Ordering::Relaxed) { break; }
        let pos = n + out.gen.len() - 1;
        m.forward_v(&[Row { slot: si, tok, pos, logits: false }], false)?;
        cur = m.score_rows(0, &[-1])?[0];
        cur_row = 0;
    }
    out.decode_s = t1.elapsed().as_secs_f64();
    Ok(out)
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
    dual_sam_lookup_ml(pmap, gmap, toks, plen, max_k, min_gram, min_cont, hot_edit).0
}
/// Same lookup, also returning the length of the matched suffix (0 when nothing was found).
fn dual_sam_lookup_ml(
    pmap: &std::collections::HashMap<u64, [u32; 4]>,
    gmap: &std::collections::HashMap<u64, [u32; 2]>,
    toks: &[u32],
    plen: usize,
    max_k: usize,
    min_gram: usize,
    min_cont: usize,
    hot_edit: bool,
) -> (Vec<u32>, usize) {
    let n = toks.len();
    if max_k == 0 || n < 4 + min_cont { return (vec![], 0); }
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
    if best_ml < min_gram || best_pos == 0 { return (vec![], 0); }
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
    if e >= best_pos + min_cont { (toks[best_pos..e].to_vec(), best_ml) } else { (vec![], 0) }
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
    let tree_b_sampled = env_usize("FERRITE_TREE_B_SAMPLED", 12).clamp(2, TREE_MAX);
    let tree_b_high = env_usize("FERRITE_TREE_B_HIGH", 16).clamp(2, TREE_MAX);
    let tree_ema_thresh: f32 = std::env::var("FERRITE_TREE_EMA").ok().and_then(|x| x.parse().ok()).unwrap_or(99.0);
    let c8_b = env_usize("FERRITE_DF_C8_B", 6);
    let c8_tau: f32 = std::env::var("FERRITE_DF_C8_TAU").ok().and_then(|x| x.parse().ok()).unwrap_or(surv_tau);
    let c64_b = env_usize("FERRITE_DF_C64_B", 6);
    // FERRITE_DF_MIN_KEEP (default 3): drafts always kept by the survival cut in multi-stream rounds (<= 16 streams).
    let df_min_keep = env_usize("FERRITE_DF_MIN_KEEP", 3).max(1);
    let tree_tau_g: f32 = std::env::var("FERRITE_TREE_TAU_G").ok().and_then(|x| x.parse().ok()).unwrap_or(0.0);
    let tree_tau_s: f32 = std::env::var("FERRITE_TREE_TAU_S").ok().and_then(|x| x.parse().ok()).unwrap_or(0.0);
    let sub_hi = m.dflash_sub_hi();
    // Thinking-loop guard: when the reasoning repeats itself verbatim (period >= 8 tokens, >= 3 copies and >= FERRITE_THINK_GUARD_MIN
    // tokens), forbid the token that would continue the cycle; from the third detection on, close the thinking block instead.
    let think_guard = std::env::var("FERRITE_THINK_GUARD").map(|v| v != "0").unwrap_or(false);
    let guard_min = env_usize("FERRITE_THINK_GUARD_MIN", 96);
    let mut nguard = (0u64, 0u64);
    let pld_sampled = use_pld && std::env::var("FERRITE_PLD_SAMPLED").map(|v| v != "0").unwrap_or(false);
    let pld_min_ema = std::env::var("FERRITE_PLD_MIN_EMA").ok().and_then(|x| x.parse::<f32>().ok()).unwrap_or(2.0);
    let conf = std::env::var("FERRITE_MTP_CONF").ok().and_then(|x| x.parse::<f32>().ok()).unwrap_or(0.6);
    let spec_k = if use_df { m.dflash_block_size().max(TREE_MAX).saturating_sub(1).max(if use_pld { pld_k } else { 0 }) } else { env_usize("FERRITE_SPEC_K", 6) };
    let spec_rows = env_usize("FERRITE_SPEC_ROWS", if nslot >= 32 { 640 } else { 256 });
    eprintln!("ferrite: spec {} (k {spec_k}, row budget {spec_rows}, pld={use_pld}, adaptive={adaptive_df}, tree={use_tree}[g={tree_b_greedy},s={tree_b_sampled}])", if use_df { "dflash2" } else if use_mtp { "mtp" } else if spec { "ngram" } else { "off" });
    let mut slots: Vec<Option<Seq>> = (0..nslot).map(|_| None).collect();
    let prefix = std::env::var("FERRITE_PREFIX").map(|v| v != "0").unwrap_or(true);
    let verify = spec || prefix;
    let mut cached: Vec<Option<Vec<u32>>> = vec![None; nslot];
    let mut cached_salt: Vec<u64> = vec![0; nslot];
    // Lab (FERRITE_XSNAP=K): K extra resume points per slot, taken every `xstride` prompt tokens, so a request that
    // shares only part of an earlier prompt (a branch, a rewind, an edited history, a warm-up) resumes from the
    // deepest point both still share. xs[slot] = (prefix length, snapshot index); xtok[slot] = the slot's last prompt.
    let xk = crate::model::xsnap();
    let xstride = env_usize("FERRITE_XSNAP_STRIDE", 4096).max(64);
    let mut xs: Vec<Vec<(usize, usize)>> = vec![vec![]; nslot];
    let mut xtok: Vec<Vec<u32>> = vec![vec![]; nslot];
    let mut xsalt: Vec<u64> = vec![0; nslot];
    let (mut xhit, mut xhit_tok) = (0u64, 0u64);
    if xk > 0 { eprintln!("ferrite: lab multi-snapshot on ({xk} per slot, every {xstride} tokens)"); }
    let mut used = vec![0u64; nslot]; let mut tick = 0u64; let (mut nhit, mut nhit_tok) = (0u64, 0u64);
    eprintln!("ferrite: prefix cache {}", if prefix { "on" } else { "off" });
    let mut queue: std::collections::VecDeque<Job> = Default::default();
    let replay_dir = std::env::var("FERRITE_REPLAY").ok();
    // Payoff controller for a single greedy stream (0 = the fixed rules below, as before).
    let ctl_on = use_df && std::env::var("FERRITE_CTL").map(|v| v != "0").unwrap_or(true);
    // FERRITE_CTL_AB=1 (measurement): a request with an even `seed` runs without the controller, so both can share one server.
    let ctl_ab = std::env::var("FERRITE_CTL_AB").is_ok();
    let spec_ab = std::env::var("FERRITE_SPEC_AB").is_ok();
    let ctl_cfg = CtlCfg {
        use_pld, pld_sampled, use_tree: use_tree && std::env::var("FERRITE_CTL_TREE").map(|v| v != "0").unwrap_or(false),
        pld_cap: pld_k.min(spec_rows.saturating_sub(1)).min(env_usize("FERRITE_CTL_PLD_ROWS", 31).clamp(5, CT_MAXR - 2) - 1), pld_n, maxpos, sub_hi,
        tree_b: tree_b_greedy, tree_b_s: tree_b_sampled, tree_b_h: tree_b_high, sampled_b: env_usize("FERRITE_DF_SAMPLED_B", 16).clamp(2, TREE_MAX), tree_tau: tree_tau_g, tree_tau_s,
        probe_every: env_usize("FERRITE_CTL_PROBE", 24) as u32, probe_len: env_usize("FERRITE_CTL_PROBE_LEN", 3) as u32,
        gate: std::env::var("FERRITE_CTL_GATE").ok().and_then(|x| x.parse().ok()).unwrap_or(1.0),
        reuse: std::env::var("FERRITE_CTL_REUSE").map(|v| v != "0").unwrap_or(true),
        reuse_gate: std::env::var("FERRITE_CTL_REUSE_GATE").ok().and_then(|x| x.parse().ok()).unwrap_or(1.0),
        debug: std::env::var("FERRITE_CTL_DEBUG").is_ok(),
        tree_ab: ctl_ab && use_tree,
    };
    let mut costs = Costs::new();
    eprintln!("ferrite: payoff controller {}", if ctl_on { "on (single stream greedy+sampled)" } else { "off" });
    let lprof = std::env::var("FERRITE_LOOP_PROF").is_ok();
    let mut ldump = std::env::var("FERRITE_LOOP_DUMP").ok().and_then(|p| std::fs::File::create(p).ok()).map(std::io::BufWriter::new);
    let mut lp = [0.0f64; 6]; let mut lpn = 0u64; let mut lprows = 0u64; let mut lpld = [0u64; 3];
    let mut npass = 0u64; let mut nrows = 0u64; let mut nemit = 0u64; let mut tpass = 0.0f64; let mut tlog = Instant::now();
    // FERRITE_SCHED_ALT=1: while prompts are pending and streams decode, alternate prompt-only passes (up to FERRITE_ALT_CHUNK
    // rows, default MMAX; no decode rows, so no verify-mode prompt rows and no VCAP cap) with decode-only passes (graphable).
    let sched_alt = env_usize("FERRITE_SCHED_ALT", 0) != 0;
    let alt_chunk = env_usize("FERRITE_ALT_CHUNK", mmax).clamp(64, mmax);
    let mut alt_pre_turn = true;
    // FERRITE_ALT_TAIL1=1: a prompt's last row (the verify row that yields its first token) never rides in a prompt chunk: in ALT
    // prompt turns the chunk stops one row short and the row joins the next decode pass; outside ALT a pass in which a prompt
    // ends takes no further prompt rows (they would run as slow verify rows).
    let alt_tail1 = env_usize("FERRITE_ALT_TAIL1", 0) != 0;
    // FERRITE_ALT_GAP_MS=x (ALT only): skip a decode turn while the decoders' last round plus one more prompt chunk stays under x ms.
    let alt_gap_ms = env_usize("FERRITE_ALT_GAP_MS", 0) as f64;
    let mut last_dec_end = Instant::now();
    let mut last_pre_ms = 0.0f64;
    // FERRITE_SCHED_TRACE=<file> (measurement): one line per scheduler event (job admit, pass, finish), times in ms from engine start.
    let t_epoch = Instant::now();
    let mut strace = std::env::var("FERRITE_SCHED_TRACE").ok().and_then(|p| std::fs::File::create(p).ok()).map(std::io::BufWriter::new);
    macro_rules! tr { ($($a:tt)*) => { if let Some(f) = strace.as_mut() { use std::io::Write; let _ = writeln!(f, $($a)*); } } }
    macro_rules! trflush { () => { if let Some(f) = strace.as_mut() { use std::io::Write; let _ = f.flush(); } } }
    let ms_of = |t: Instant| t.saturating_duration_since(t_epoch).as_secs_f64() * 1e3;
    loop {
        if xk > 0 {
            for si in 0..nslot {
                let Some(q) = slots[si].as_ref() else { continue };
                let (at, n) = (q.next, q.job.r.prompt.len());
                if at == 0 || at + 1 >= n || at % xstride != 0 || at <= q.cached || xs[si].iter().any(|x| x.0 == at) { continue; }
                // A free index, else drop one: the shallowest point that is not on the coarse (8x) grid, else the shallowest.
                let j = match (0..xk).find(|j| !xs[si].iter().any(|x| x.1 == *j)) {
                    Some(j) => j,
                    None => {
                        let pick = xs[si].iter().enumerate().filter(|(_, x)| x.0 % (8 * xstride) != 0).min_by_key(|(_, x)| x.0).map(|(i, _)| i)
                            .unwrap_or_else(|| xs[si].iter().enumerate().min_by_key(|(_, x)| x.0).map(|(i, _)| i).unwrap());
                        xs[si].remove(pick).1
                    }
                };
                m.snapshot_slot_x(si, j, true)?;
                xs[si].push((at, j));
            }
        }
        if slots.iter().all(|s| s.is_none()) && queue.is_empty() {
            trflush!();
            match rx.recv() { Ok(j) => queue.push_back(j), Err(_) => return Ok(()) }
        }
        while let Ok(j) = rx.try_recv() { queue.push_back(j); }
        while slots.iter().any(|s| s.is_none()) {
            let Some(job) = queue.pop_front() else { break };
            if let Some(so) = &job.score_out {
                let si = (0..nslot).filter(|&i| slots[i].is_none()).min_by_key(|&i| used[i]).unwrap();
                tick += 1; used[si] = tick;
                cached[si] = None;
                let r = score_job(m, si, &job.r, mmax, maxpos, &job.cancel).map_err(|e| e.to_string());
                let _ = so.send(r);
                continue;
            }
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
                        if c.len() >= 16 && c.len() < p.len() && cached_salt[si] == job.r.salt && &p[..c.len()] == &c[..] && best.map(|b| c.len() > b.1).unwrap_or(true) {
                            best = Some((si, c.len()));
                        }
                    }
                }
            }
            // Lab: a deeper shared point among the extra snapshots of any free slot?
            let mut xbest: Option<(usize, usize, usize)> = None; // (slot, length, snapshot index)
            if prefix && xk > 0 {
                for sj in 0..nslot {
                    if slots[sj].is_some() || xs[sj].is_empty() || xsalt[sj] != job.r.salt { continue; }
                    let l = p.iter().zip(xtok[sj].iter()).take_while(|(a, b)| a == b).count();
                    for &(len, j) in &xs[sj] {
                        if len <= l && len < p.len() && len > best.map(|b| b.1).unwrap_or(0) && xbest.map(|b| len > b.1).unwrap_or(true) { xbest = Some((sj, len, j)); }
                    }
                }
            }
            let (si, hit) = match (xbest, best) { (Some(x), _) => (x.0, x.1), (None, Some(b)) => b, (None, None) => ((0..nslot).filter(|&i| slots[i].is_none()).min_by_key(|&i| used[i]).unwrap(), 0) };
            tick += 1; used[si] = tick;
            if let Some((_, len, j)) = xbest { m.snapshot_slot_x(si, j, false)?; cached[si] = None; xhit += 1; xhit_tok += len as u64; }
            else if hit > 0 { m.snapshot_slot(si, false)?; nhit += 1; nhit_tok += hit as u64; } else { m.reset_slot(si)?; cached[si] = None; }
            if xk > 0 {
                // Resume points deeper than what the new prompt shares with the old one are about to be overwritten.
                let l = if xsalt[si] == job.r.salt { p.iter().zip(xtok[si].iter()).take_while(|(a, b)| a == b).count() } else { 0 };
                xs[si].retain(|x| x.0 <= l);
                xtok[si] = p.clone(); xsalt[si] = job.r.salt;
            }
            let seed = job.r.seed.unwrap_or(0x9E3779B97F4A7C15 ^ (job.t0.elapsed().as_nanos() as u64) ^ ((si as u64) << 32)) | 1;
            let toks = job.r.prompt.clone();
            if let Ok(f) = std::env::var("FERRITE_DUMP_PROMPT") {
                use std::io::Write;
                if let Ok(mut fh) = std::fs::OpenOptions::new().create(true).append(true).open(&f) {
                    let _ = writeln!(fh, "{{\"name\":\"p{}\",\"prompt_token_ids\":{:?}}}", toks.len(), toks);
                }
            }
            let in_think0 = job.r.think_end.is_some();
            tr!("J {:.2} arr {:.2} slot {si} rid {tick} plen {} hit {hit} max {}", ms_of(Instant::now()), ms_of(job.t0), toks.len(), job.r.max_tokens);
            let mut sam_prompt = std::collections::HashMap::with_capacity(toks.len().min(65536));
            if use_pld {
                for end in 4..=toks.len() { sam_prompt_push(&mut sam_prompt, &toks, end); }
            }
            let forced: Option<Vec<u32>> = replay_dir.as_ref().and_then(|d| std::fs::read_to_string(format!("{d}/{}.tok", toks.len())).ok())
                .map(|t| t.split_whitespace().filter_map(|x| x.parse().ok()).collect());
            let n_sub_p = toks.iter().filter(|&&t| tok_in_sub(t, sub_hi)).count();
            let sub_miss_ema = if sub_hi > 0 && n_sub_p * 10 >= toks.len() * 9 { 0.0 } else { 1.0 };
            slots[si] = Some(Seq {
                drafts: vec![], df_cands: vec![], df_q: vec![], job, next: hit, pos: hit, last: 0, ngen: 0,
                t_first: None, rng: seed, rounds: 0, toks, drafted: 0, accepted: 0, cached: hit,
                acc_ema: 4.5, is_pld: false, pld_ema: 2.5, pld_cool: 0, pld_back: 16,
                in_think: in_think0, grams: Default::default(), guard_act: None, guard_hits: 0,
                sam_prompt, sam_gen: Default::default(), pld_last_acc: 0, sub_miss_ema, draft_tree: None,
                prof: Default::default(), pend_ms: 0.0, rid: tick, forced, ctl: Box::new(Ctl::new()),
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
                            let tok = q.forced.as_ref().and_then(|f| f.get(q.ngen + emit.len()).copied()).unwrap_or(tok);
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
                                let tk = m.topk64_of_nuc(u, top_k, temp, top_p)?;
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
                    if ldump.is_some() {
                        let amv: Vec<u32> = (0..tr.n).map(|u| m.head_amax(u)).collect();
                        let mut t2 = vec![];
                        for &u in &path { let tk = m.topk64_of(u, 2)?; t2.push((tk[0].0, tk[0].1, tk[1].0, tk[1].1)); }
                        dump_round(&mut ldump, q.rid, 1, q.ngen, tr.n, dt, q.pend_ms, &tr.toks[..tr.n], &amv, &tr.q[..tr.n], &tr.par[..tr.n], &emit, &t2);
                    }
                    q.ctl.update(&mut costs, pos0 + 1 > 2051, tr.n, (dt * 1e3) as f32, n_acc, emit.len(), (q.pend_ms * 1e3) as f32, &[], None);
                    if lprof { prof_round(q, 1, tr.n, dt, n_acc, tr.n - 1, emit.len()); }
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
                        q.sub_miss_ema = 0.92 * q.sub_miss_ema + if tok_in_sub(t, sub_hi) { 0.0 } else { 0.08 };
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
                        if lprof { prof_print(q); }
                        if let Some(f) = ldump.as_mut() { use std::io::Write; let _ = f.flush(); }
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
                    // Draft next round for slot si under payoff controller (greedy & sampled!)
                    let ctl_here = ctl_on && slots[si].as_ref().map(|q| !(ctl_ab && q.job.r.seed.map(|x| x % 2 == 0).unwrap_or(false))).unwrap_or(false);
                    if ctl_here {
                        ctl_draft(slots[si].as_mut().unwrap(), m, &costs, &ctl_cfg, si)?;
                    } else if let Some(q) = slots[si].as_mut() {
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
                                let use_sub = sub_hi > 0 && q.sub_miss_ema < 0.15;
                                let want_tree = !is_g || q.acc_ema < tree_ema_thresh;
                                let tb_base = if is_g { tree_b_greedy } else if q.job.r.temperature > 0.75 { tree_b_high } else { tree_b_sampled };
                                let tb_use = if adaptive_df {
                                    if q.acc_ema < 1.8 { tb_base.min(5) }
                                    else if q.acc_ema < 2.6 { tb_base.min(8) }
                                    else { tb_base }
                                } else { tb_base };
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
                    if let Some(q) = slots[si].as_mut() { q.pend_ms = tl.elapsed().as_secs_f64(); }
                    tr!("P {:.2} fwd {:.2} post {:.2} rows {} dec {} nd 1 pre 0 live {live_dec} emit {} tree", ms_of(tp), dt * 1e3, (tp.elapsed().as_secs_f64() - dt) * 1e3, tr.n, tr.n, emit.len());
                    if any_fin { tr!("D {:.2} slot {si}", ms_of(Instant::now())); trflush!(); }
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
        let alt_now = sched_alt && live_dec > 0 && has_pre;
        if alt_now && alt_gap_ms > 0.0 && !alt_pre_turn {
            // the coming turn is a decode turn: skip it (stay on prompts) while the gap budget allows
            let fin1 = alt_tail1 && (0..nslot).any(|si| slots[si].as_ref().map(|q| q.next + 1 == q.job.r.prompt.len()).unwrap_or(false));
            if !fin1 && last_dec_end.elapsed().as_secs_f64() * 1e3 + 1.15 * last_pre_ms < alt_gap_ms { alt_pre_turn = true; }
        }
        let (alt_skip_dec, alt_skip_pre) = if alt_now { alt_pre_turn = !alt_pre_turn; (!alt_pre_turn, alt_pre_turn) } else { (false, false) };
        for si in 0..nslot {
            if alt_skip_dec { break; }
            if let Some(q) = &slots[si] {
                if q.next >= q.job.r.prompt.len() {
                    let room = q.job.r.max_tokens.saturating_sub(q.ngen + 1).min(maxpos.saturating_sub(q.pos + 2));
                    // FERRITE_SPEC_AB=1 (measurement): requests with an odd seed verify no drafts (one-row passes, as FERRITE_SPEC=off)
                    let d = if kcap == 0 || (spec_ab && q.job.r.seed.map(|x| x % 2 == 1).unwrap_or(false)) { vec![] }
                            else if use_df {
                                    let eff_k = if q.ctl.made { kcap } else if adaptive_df && !q.is_pld {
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
        let row_lim = if has_dec { vcap } else if alt_now { alt_chunk } else { mmax };
        let mut prompt_segs: Vec<(usize, usize, bool)> = vec![];
        let mut pseg_b0: Vec<usize> = vec![];
        let mut order: Vec<usize> = (0..nslot).filter(|&si| slots[si].as_ref().map(|q| q.next < q.job.r.prompt.len() && (!alt_skip_pre || (alt_tail1 && q.next + 1 == q.job.r.prompt.len()))).unwrap_or(false)).collect();
        order.sort_by_key(|&si| slots[si].as_ref().unwrap().job.t0);
        for si in order {
            if alt_tail1 && prompt_segs.iter().any(|p| p.2) { break; }
            let eff_lim = if prefix && prompt_segs.iter().any(|p| p.2) { vcap } else { row_lim };
            if rows.len() >= eff_lim { break; }
            let q = slots[si].as_mut().unwrap();
            let n = q.job.r.prompt.len();
            let rem = n - q.next;
            let room = eff_lim - rows.len();
            let mut take = rem.min(room);
            if alt_tail1 && alt_now && !alt_skip_pre && q.next + take == n {
                take -= 1;
                if take == 0 { continue; }
            }
            if xk > 0 {
                // End this pass exactly on the next resume point, so the state there can be saved.
                let c = (q.next / xstride + 1) * xstride;
                if c + 1 < n && q.next + take > c { take = c - q.next; }
            }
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
        if plan.iter().any(|p| p.2) { last_dec_end = Instant::now(); } else if !prompt_segs.is_empty() { last_pre_ms = dt * 1e3; }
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
                    let tok = q.forced.as_ref().and_then(|f| f.get(q.ngen + n).copied()).unwrap_or(tok);
                    emit.push(tok);
                    if tok != d[n] { break; }
                    n += 1;
                }
                if n == d.len() {
                    if m.head_margin(base + n) < hmt {
                        let _ = m.exact_head_range(base + n, 1)?;
                    }
                    let tok = m.head_amax(base + n);
                    emit.push(q.forced.as_ref().and_then(|f| f.get(q.ngen + n).copied()).unwrap_or(tok));
                }
                q.drafted += d.len() as u64; q.accepted += n as u64;
                if is_dec && q.ctl.made && rows.len() != nlog {
                    // Shared pass (another stream or a prompt chunk): not a sample of this stream's own costs.
                    q.ctl.made = false; q.ctl.left_ok = false; q.ctl.streak_k = 0;
                }
                if is_dec && q.ctl.made {
                    if d.len() != q.ctl.cur_k { q.ctl.cur_k = d.len(); q.ctl.left.clear(); q.ctl.left_q.clear(); }
                    let conf: Vec<f32> = if q.is_pld { vec![] } else { q.df_q.iter().take(d.len()).map(|a| a[0]).collect() };
                    q.ctl.update(&mut costs, rows[base].pos + 1 > 2051, rows.len(), (dt * 1e3) as f32, n, n + 1, (q.pend_ms * 1e3) as f32, &conf, if n == d.len() { emit.last().copied() } else { None });
                }
                if is_dec && q.is_pld { q.pld_last_acc = n; }
                if is_dec && strace.is_some() {
                    let qs: Vec<String> = if q.is_pld { vec![] } else { q.df_q.iter().take(d.len()).map(|x| format!("{:.3}", x[0])).collect() };
                    tr!("R {} nd {} d {} acc {n} pld {} pos {} q {}", q.rid, live_dec, d.len(), q.is_pld as u8, rows[base].pos, qs.join(","));
                }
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
                        let tk = m.topk64_of_nuc(base + e, q.job.r.top_k, q.job.r.temperature, q.job.r.top_p)?;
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
                        let tk = m.topk64_of_nuc(base + d.len(), q.job.r.top_k, q.job.r.temperature, q.job.r.top_p)?;
                        target_dist_topk(&tk, q.job.r.temperature, q.job.r.top_k, q.job.r.top_p)
                    } else {
                        let lg = m.logits_of(base + d.len())?;
                        target_dist(&lg, q.job.r.temperature, q.job.r.top_k, q.job.r.top_p)
                    };
                    emit.push(sample_from_dist(&dist, &mut q.rng));
                }
                q.drafted += d.len() as u64; q.accepted += n_acc as u64;
                if q.ctl.made && rows.len() != nlog { q.ctl.made = false; q.ctl.streak_k = 0; }
                if q.ctl.made {
                    if d.len() != q.ctl.cur_k { q.ctl.cur_k = d.len(); }
                    q.ctl.update(&mut costs, rows[base].pos + 1 > 2051, rows.len(), (dt * 1e3) as f32, n_acc, emit.len(), (q.pend_ms * 1e3) as f32, &[], None);
                }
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
                    let tk = m.topk64_of_nuc(base, q.job.r.top_k, q.job.r.temperature, q.job.r.top_p)?;
                    target_dist_topk(&tk, q.job.r.temperature, q.job.r.top_k, q.job.r.top_p)
                } else {
                    let lg = m.logits_of(base)?;
                    target_dist(&lg, q.job.r.temperature, q.job.r.top_k, q.job.r.top_p)
                };
                emit.push(sample_from_dist(&dist, &mut q.rng));
            }
            if lprof || ldump.is_some() {
                let src = if d.is_empty() { 3 } else if q.is_pld { 2 } else { 0 };
                let nacc = emit.len().saturating_sub(1).min(d.len());
                if ldump.is_some() {
                    let amv: Vec<u32> = (0..nlog).map(|i| m.head_amax(base + i)).collect();
                    let qv: Vec<f32> = if q.is_pld { vec![] } else { q.df_q.iter().take(d.len()).map(|a| a[0]).collect() };
                    let mut t2 = vec![];
                    if q.guard_act.is_none() { for i in 0..emit.len().min(nlog) { let tk = m.topk64_of(base + i, 2)?; t2.push((tk[0].0, tk[0].1, tk[1].0, tk[1].1)); } }
                    dump_round(&mut ldump, q.rid, src, q.ngen, rows.len(), dt, q.pend_ms, &d, &amv, &qv, &[], &emit, &t2);
                }
                if lprof { prof_round(q, src, rows.len(), dt, nacc, d.len(), emit.len()); }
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
                q.sub_miss_ema = 0.92 * q.sub_miss_ema + if tok_in_sub(t, sub_hi) { 0.0 } else { 0.08 };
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
                if lprof { prof_print(q); }
                if let Some(f) = ldump.as_mut() { use std::io::Write; let _ = f.flush(); }
                let tf = q.t_first.unwrap();
                let st = GenStats { prefill_s: (tf - q.job.t0).as_secs_f64(), decode_s: tf.elapsed().as_secs_f64(), rounds: q.rounds, drafted: q.drafted, accepted: q.accepted, cached: q.cached as u64 };
                let _ = q.job.out.send(Ev::Done(st));
                any_fin = true;
                tr!("D {:.2} slot {si} ngen {}", ms_of(Instant::now()), q.ngen);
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
                    cached_salt[si] = slots[si].as_ref().map(|q| q.job.r.salt).unwrap_or(0);
                }
                m.commit_rows(&fin)?;
            }
            m.finish_commit();
        }
        lp[3] += tl.elapsed().as_secs_f64(); tl = Instant::now();
        let ctl_si = if ctl_on && use_df {
            let dec: Vec<usize> = (0..nslot).filter(|&si| slots[si].as_ref().map(|q| q.next >= q.job.r.prompt.len()).unwrap_or(false)).collect();
            let pre = (0..nslot).any(|si| slots[si].as_ref().map(|q| q.next < q.job.r.prompt.len()).unwrap_or(false));
            if dec.len() == 1 && !pre && slots[dec[0]].as_ref().map(|q| !(ctl_ab && q.job.r.seed.map(|x| x % 2 == 0).unwrap_or(false))).unwrap_or(false) { Some(dec[0]) } else { None }
        } else { None };
        if let Some(si) = ctl_si {
            ctl_draft(slots[si].as_mut().unwrap(), m, &costs, &ctl_cfg, si)?;
        } else if use_df {
            for q in slots.iter_mut().flatten() { q.ctl.made = false; }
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
                let ema = slots[si].as_ref().map(|q| q.acc_ema).unwrap_or(3.0);
                let tb_base = if is_g { tree_b_greedy } else if temp > 0.75 { tree_b_high } else { tree_b_sampled };
                let tb = if adaptive_df {
                    if ema < 1.8 { tb_base.min(5) } else if ema < 2.6 { tb_base.min(8) } else { tb_base }
                } else { tb_base };
                if pos + tb < maxpos {
                    let use_sub = sub_hi > 0 && slots[si].as_ref().map(|q| q.sub_miss_ema < 0.15).unwrap_or(false);
                    let trees = m.dflash_draft_tree(&[(si, pos, last, temp, is_g, top_p)], bsz, tb, use_sub)?;
                    if let Some(mut tr) = trees.into_iter().next() {
                        prune_tree(&mut tr, if is_g { tree_tau_g } else { tree_tau_s }, if is_g { 4 } else { 6 });
                        if let Some(q) = slots[si].as_mut() { q.draft_tree = Some(tr); }
                    }
                }
            } else if !df_reqs.is_empty() {
                let n_sub = df_reqs.iter().filter(|&&(si, _, _, _, _, _)| slots[si].as_ref().map(|q| q.sub_miss_ema < 0.15).unwrap_or(false)).count();
                let use_sub = sub_hi > 0 && if df_reqs.len() >= 8 { n_sub * 10 >= df_reqs.len() * 8 } else { n_sub == df_reqs.len() };
                let out = m.dflash_draft(&df_reqs, &unifs, bsz, use_sub)?;
                let tau_eff = if live_after > 16 { 0.0 } else if live_after >= 6 { c8_tau } else { surv_tau };
                let min_keep = if live_after > 16 { 2usize } else { df_min_keep };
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
        { let dms = tl.elapsed().as_secs_f64(); for q in slots.iter_mut().flatten() { q.pend_ms = dms; } }
        if strace.is_some() {
            let pre_rows: usize = prompt_segs.iter().map(|x| x.1).sum();
            tr!("P {:.2} fwd {:.2} post {:.2} rows {} dec {} nd {} pre {pre_rows} live {live_dec} emit {} v{}", ms_of(tp), dt * 1e3, (tp.elapsed().as_secs_f64() - dt) * 1e3, rows.len(), rows.len() - pre_rows, keep.len(), keep.iter().map(|k| k.1).sum::<usize>(), need_verify as u8);
            if any_fin { trflush!(); }
        }
        if lprof && any_fin {
            let n = lpn.max(1) as f64;
            eprintln!("ferrite: loop-prof {lpn} passes, {:.2} rows/pass, ms/pass: fwd {:.2} accept {:.2} absorb {:.2} commit {:.2} draft {:.2}", lprows as f64 / n, lp[0] * 1e3 / n, lp[1] * 1e3 / n, lp[2] * 1e3 / n, lp[3] * 1e3 / n, lp[4] * 1e3 / n);
            eprintln!("ferrite: loop-prof sampled lookup rounds {} drafted {} accepted {}", lpld[0], lpld[1], lpld[2]);
            lp = [0.0; 6]; lpn = 0; lprows = 0; lpld = [0; 3];
        }
        if tlog.elapsed().as_secs_f64() > 30.0 {
            let live = slots.iter().filter(|s| s.is_some()).count();
            eprintln!("ferrite: prefix hits {nhit} ({nhit_tok} tokens), lab partial hits {xhit} ({xhit_tok} tokens)");
            eprintln!("ferrite: {npass} passes, {nrows} rows, {nemit} tokens out ({:.0} tok/s), {:.1} ms/pass, {:.0} rows/s, live {live}, queued {}, rows past 2051 {}",
                      nemit as f64 / tlog.elapsed().as_secs_f64(), tpass * 1e3 / npass.max(1) as f64, nrows as f64 / tpass.max(1e-9), queue.len(), m.bat.as_ref().unwrap().long_rows);
            if let Some(r) = m.prof_report() { eprintln!("ferrite: {r}"); }
            if think_guard { eprintln!("ferrite: thinking-loop guard: {} cycle breaks, {} forced </think>", nguard.0, nguard.1); }
            if let Some((c, g, sm)) = m.head2_stats() { eprintln!("ferrite: screened head: {c} passes, {g} greedy-margin fallbacks, {sm} sampling-margin fallbacks"); }
            tlog = Instant::now(); npass = 0; nrows = 0; nemit = 0; tpass = 0.0;
        }
    }
}
