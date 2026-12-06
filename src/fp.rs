//! Scalar float format helpers (CPU reference side).
#![allow(dead_code)]
pub fn bf16_to_f32(b: u16) -> f32 { f32::from_bits((b as u32) << 16) }
pub fn f32_to_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    if x.is_nan() { return 0x7fc0; }
    let r = 0x7fff + ((u >> 16) & 1);
    ((u + r) >> 16) as u16
}
/// OCP FP8 E4M3 (fn: no inf, 0x7f/0xff = NaN).
pub fn e4m3_to_f32(b: u8) -> f32 {
    let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xf) as i32;
    let m = (b & 7) as f32;
    if e == 0xf && (b & 7) == 7 { return f32::NAN; }
    if e == 0 { s * m / 8.0 * 2f32.powi(-6) } else { s * (1.0 + m / 8.0) * 2f32.powi(e - 7) }
}
/// FP4 E2M1 nibble -> value.
pub const E2M1: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
/// lm20 2-bit code -> value (codes are exact E2M1 values; TensorFold lm20.py).
pub const LM20: [f32; 4] = [0.5, 2.0, -0.5, -2.0];
