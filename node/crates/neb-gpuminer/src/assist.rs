//! Scan a bounded suffix of settled triple-enabled jobs on Apple silicon.
//! Four consecutive nonces occupy the four independent NEON lanes.
use super::*;
use std::arch::aarch64::*;
use std::sync::atomic::{AtomicU32, Ordering};
type V = uint32x4_t;
#[inline(always)]
fn rot<const L: i32, const R: i32>(v: V) -> V {
    // SAFETY: Apple silicon has NEON. Each shift pair sums to 32.
    unsafe { vsriq_n_u32::<R>(vshlq_n_u32::<L>(v), v) }
}
#[inline(always)]
fn mix<const HASH: bool>(s: &mut [V; 16], i: usize, j: usize, k: usize, l: usize, x: V, y: V) {
    // SAFETY: NEON is part of the Apple silicon target.
    unsafe {
        s[i] = vaddq_u32(vaddq_u32(s[i], s[j]), x);
        s[l] = vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(veorq_u32(s[l], s[i]))));
        s[k] = vaddq_u32(s[k], s[l]);
        let t = veorq_u32(s[j], s[k]);
        s[j] = if HASH { rot::<20, 12>(t) } else { rot::<12, 20>(t) };
        s[i] = vaddq_u32(vaddq_u32(s[i], s[j]), y);
        let t = veorq_u32(s[l], s[i]);
        s[l] = if HASH { rot::<24, 8>(t) } else { rot::<8, 24>(t) };
        s[k] = vaddq_u32(s[k], s[l]);
        let t = veorq_u32(s[j], s[k]);
        s[j] = if HASH { rot::<25, 7>(t) } else { rot::<7, 25>(t) };
    }
}
#[inline(always)]
fn round<const HASH: bool>(s: &mut [V; 16], m: &[V; 16], p: [usize; 16], first: bool) {
    if !first {
        mix::<HASH>(s, 0, 4, 8, 12, m[p[0]], m[p[1]]);
        mix::<HASH>(s, 1, 5, 9, 13, m[p[2]], m[p[3]]);
        mix::<HASH>(s, 2, 6, 10, 14, m[p[4]], m[p[5]]);
        mix::<HASH>(s, 3, 7, 11, 15, m[p[6]], m[p[7]]);
    }
    mix::<HASH>(s, 0, 5, 10, 15, m[p[8]], m[p[9]]);
    mix::<HASH>(s, 1, 6, 11, 12, m[p[10]], m[p[11]]);
    mix::<HASH>(s, 2, 7, 8, 13, m[p[12]], m[p[13]]);
    mix::<HASH>(s, 3, 4, 9, 14, m[p[14]], m[p[15]]);
}
#[inline(always)]
fn four(args: &[u32; 41], start: u32, n: u32) -> ([[u32; 4]; 8], [[u32; 4]; 16]) {
    // SAFETY: Apple silicon has NEON. The load reads exactly four valid u32s.
    // The vector and array representations contain the same four u32 lanes.
    unsafe {
        let zero = vdupq_n_u32(0);
        let mut m = [zero; 16];
        for i in 0..3 {
            m[i] = vdupq_n_u32(args[8 + i]);
        }
        m[3] = vld1q_u32([start, start.wrapping_add(1), start.wrapping_add(2), start.wrapping_add(3)].as_ptr());
        // prepare_header stopped at the nonce word in the second BLAKE3 column.
        let mut s = std::array::from_fn(|i| vdupq_n_u32(args[24 + i]));
        s[1] = vaddq_u32(vaddq_u32(s[1], s[5]), m[3]);
        s[13] = rot::<24, 8>(veorq_u32(s[13], s[1]));
        s[9] = vaddq_u32(s[9], s[13]);
        s[5] = rot::<25, 7>(veorq_u32(s[5], s[9]));
        round::<true>(&mut s, &m, [8; 16], true);
        round::<true>(&mut s, &m, [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8], false);
        round::<true>(&mut s, &m, [3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1], false);
        round::<true>(&mut s, &m, [10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6], false);
        round::<true>(&mut s, &m, [12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4], false);
        round::<true>(&mut s, &m, [9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7], false);
        round::<true>(&mut s, &m, [11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13], false);
        let key: [V; 8] = std::array::from_fn(|i| veorq_u32(s[i], s[i + 8]));
        // Slot zero has a zero ChaCha8 counter.
        let mut c = [zero; 16];
        c[..4].copy_from_slice(&[0x61707865, 0x3320646e, 0x79622d32, 0x6b206574].map(|x| vdupq_n_u32(x)));
        c[4..12].copy_from_slice(&key);
        let mut x = c;
        for _ in 0..4 {
            round::<false>(&mut x, &[zero; 16], [0; 16], false);
        }
        let indices: [V; 16] = std::array::from_fn(|i| {
            let a = vaddq_u32(x[i], c[i]);
            vuzp2q_u32(
                vreinterpretq_u32_u64(vmull_n_u32(vget_low_u32(a), n)),
                vreinterpretq_u32_u64(vmull_high_n_u32(a, n)),
            )
        });
        (std::mem::transmute::<[V; 8], [[u32; 4]; 8]>(key), std::mem::transmute::<[V; 16], [[u32; 4]; 16]>(indices))
    }
}
// Hold strong references until every scoped reader exits. Only the rank
// bindings and output buffers may change while these commands run.
struct Table {
    ranks: Buffer,
    ids: Buffer,
    live: usize,
    samples: usize,
    single: Buffer,
    pairs: Buffer,
    triples: Option<Buffer>,
}
impl Table {
    fn new(slot: &mut MetalScanner) -> Result<Self, String> {
        let rows = slot.rows.as_mut().ok_or("missing model")?;
        let c = rows.combos.as_mut().ok_or("missing pairs")?;
        if c.builder.is_some()
            || c.args[0] != c.args[2]
            || c.triples.as_ref().is_some_and(|t| t.ready != tetra(t.limit))
        {
            return Err("unsettled shared tables".into());
        }
        // The dedicated GPU scan already requested Tagged16 bindings.
        // Retain the same Metal allocations until all CPU readers finish.
        let live = c.ranks.checked_live_ids()?.len();
        let samples = rows.live.len();
        let (ids, ranks) = c.ranks.bindings(|| &slot.device, RankLayout::Tagged16)?;
        if ranks.length() < (samples * 2) as u64 || ids.length() < (live * 4) as u64 {
            return Err("short combined rank buffer".into());
        }
        Ok(Self {
            ranks: ranks.clone(),
            ids: ids.clone(),
            live,
            samples,
            single: rows.singles.as_ref().ok_or("missing singles")?.clone(),
            pairs: c.values.clone(),
            triples: c.triples.as_ref().map(|t| t.values.clone()),
        })
    }
    fn view(&self) -> View<'_> {
        fn bytes(b: &Buffer) -> &[u8] {
            // SAFETY: These are initialized shared buffers. The completed table
            // cannot be refreshed or released during this scoped scan.
            unsafe { std::slice::from_raw_parts(b.contents().cast::<u8>(), b.length() as usize) }
        }
        View {
            // SAFETY: checked lengths, shared aligned buffers and no writer
            // during this scan. Only the initialized live IDs are read.
            ranks: unsafe { std::slice::from_raw_parts(self.ranks.contents().cast::<u16>(), self.samples) },
            // SAFETY: same completed bindings and lifetime as ranks.
            ids: unsafe { std::slice::from_raw_parts(self.ids.contents().cast::<u32>(), self.live) },
            single: bytes(&self.single),
            pairs: bytes(&self.pairs),
            triples: self.triples.as_ref().map_or(&[], bytes),
        }
    }
}
struct View<'a> {
    ranks: &'a [u16],
    ids: &'a [u32],
    single: &'a [u8],
    pairs: &'a [u8],
    triples: &'a [u8],
}
impl View<'_> {
    fn digest(&self, sum: u32, hi: u32, lo: u32) -> [u8; 32] {
        let (b, off) = if sum < 65536 {
            let id = if sum == 0 { 0 } else { 1 + self.ids[(hi - 32768) as usize] };
            (self.single, (9 * id + 1) as usize * 4)
        } else if sum < 98304 {
            let h = hi - 32768;
            (self.pairs, (h * (h + 1) / 2 + sum - hi - 32768) as usize * 32)
        } else {
            let h = hi - 32768;
            let mid = sum - hi - lo - 32768;
            (self.triples, (tetra(h) + mid * (mid + 1) / 2 + lo - 32768) as usize * 32)
        };
        b[off..off + 32].try_into().unwrap()
    }
}
fn cpu(t: &[View<'_>; 2], args: &[u32; 41], start: u32, count: u32, target: &[u8; 32], hits: &mut Vec<u32>) -> u32 {
    let mut done = 0;
    for i in (0..count).step_by(4) {
        let (keys, ix) = four(args, start + i, t[0].ranks.len() as u32);
        for lane in 0..(count - i).min(4) as usize {
            // Each live draw adds a tag and its rank. Even three ranks
            // below DENSE_KEPLER_LIMIT sum to less than a single tag. Count repeats.
            let mut sum = 0;
            let mut hi = 0;
            for row in ix {
                let r = t[0].ranks[row[lane] as usize] as u32;
                sum += r;
                hi = hi.max(r);
                if sum >= 98304 {
                    break;
                }
            }
            if sum >= 98304 {
                continue;
            }
            let words: [u32; 8] = std::array::from_fn(|w| keys[w][lane]);
            // SAFETY: Eight little-endian words have exactly 32 bytes and no padding.
            let key: [u8; 32] = unsafe { std::mem::transmute(words) };
            let mut b = 0;
            let mut max = 0;
            let mut min = u32::MAX;
            for row in slot_indices(&key, 1, t[1].ranks.len() as u32) {
                let r = t[1].ranks[row as usize] as u32;
                b += r;
                max = max.max(r);
                if r != 0 {
                    min = min.min(r);
                }
            }
            if b >= 131072 {
                continue;
            }
            let mut msg = [0; 96];
            msg[..32].copy_from_slice(&t[0].digest(sum, hi, 0));
            msg[32..64].copy_from_slice(&t[1].digest(b, max, min));
            msg[64..].copy_from_slice(&key);
            let hash = blake3::hash(&msg);
            if hash.as_bytes().iter().rev().cmp(target.iter().rev()).is_le() {
                hits.push(start + i + lane as u32);
            }
            done += 1;
        }
    }
    done
}

pub(super) const MAX_HELPERS: u8 = 6;

// A private, single-byte supervisor heartbeat. Read only at reservation
// boundaries, never while workers are claiming tiles from a shared cursor.
pub(super) struct HelperLimit {
    path: std::path::PathBuf,
    next: std::time::Instant,
    count: u8,
}

impl HelperLimit {
    pub(super) fn from_env() -> Option<Self> {
        let path = std::env::var_os("NEB_METAL_HELPER_LIMIT_FILE")?.into();
        Some(Self { path, next: std::time::Instant::now(), count: MAX_HELPERS })
    }

    fn read(&self) -> Option<u8> {
        use std::io::Read;
        let mut file = std::fs::File::open(&self.path).ok()?;
        let meta = file.metadata().ok()?;
        if meta.len() != 1 || meta.modified().ok()?.elapsed().ok()?.as_secs() >= 15 {
            return None;
        }
        let mut byte = [0];
        file.read_exact(&mut byte).ok()?;
        match byte[0] {
            b'0' | b'2' | b'4' | b'6' => Some(byte[0] - b'0'),
            _ => None,
        }
    }

    pub(super) fn current(&mut self) -> u8 {
        let now = std::time::Instant::now();
        if now >= self.next {
            self.next = now + std::time::Duration::from_secs(1);
            let count = self.read().unwrap_or(MAX_HELPERS);
            if count != self.count {
                eprintln!("Metal CPU helper limit {count}");
                self.count = count;
            }
        }
        self.count
    }
}

// The GPU owns the prefix and always keeps at least one partial dispatch.
// Freeze the end atomically before the last submission or an overflow replay.
// A canceled scan drops every speculative CPU hit.
type Suffix = (u32, Vec<u32>, u32);
pub(super) fn split(
    slots: &mut [&mut MetalScanner; 2],
    header: &[u8; 80],
    range: (u32, u32),
    chunk: u32,
    helpers: u8,
    target: &[u8; 32],
    mut run: impl FnMut(&mut [&mut MetalScanner; 2], &AtomicU32) -> Result<bool, String>,
) -> Result<Option<Suffix>, String> {
    const TILE: u32 = 8192;
    let (start, count) = range;
    if helpers == 0
        || count < 8 * chunk
        || !count.is_multiple_of(chunk)
        || slots.iter().any(|s| {
            s.rows.as_ref().and_then(|r| r.combos.as_ref()).is_none_or(|c| {
                c.builder.is_some()
                    || c.args[0] != c.args[2]
                    || c.triples.as_ref().is_some_and(|t| t.ready != tetra(t.limit))
            })
        })
        || slots[1].rows.as_ref().unwrap().combos.as_ref().unwrap().triples.is_none()
    {
        run(slots, &AtomicU32::new(0))?;
        return Ok(None);
    }
    let tables = [Table::new(slots[0])?, Table::new(slots[1])?];
    let t = &tables.each_ref().map(Table::view);
    let mut a = [0; 41];
    metal_screen::prepare_header(&mut a, (&header[..76]).try_into().unwrap(), true);
    let a = &a;
    let cursor = &AtomicU32::new(count);
    std::thread::scope(|scope| {
        let mut workers = vec![];
        for _ in 0..helpers {
            let f = move || {
                crate::scheduling::mining();
                let mut hits = vec![];
                let mut n = 0;
                let mut done = 0;
                while let Ok(end) = cursor.try_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                    if v > count - chunk + TILE { Some(v - TILE) } else { None }
                }) {
                    done += cpu(t, a, start + (end - TILE), TILE, target, &mut hits);
                    n += TILE;
                }
                (n, hits, done)
            };
            if let Ok(w) = std::thread::Builder::new().spawn_scoped(scope, f) {
                workers.push(w);
            }
        }
        let status = run(slots, cursor);
        cursor.store(0, Ordering::Relaxed);
        let mut hits = vec![];
        let mut len = 0;
        let mut done = 0;
        for w in workers {
            let (n, h, d) = w.join().map_err(|_| "CPU assist failed")?;
            hits.extend(h);
            len += n;
            done += d;
        }
        hits.sort_unstable();
        Ok((status? && len != 0).then_some((len, hits, done)))
    })
}

#[cfg(test)]
#[test]
fn helper_limit_only_accepts_fresh_single_byte_caps() {
    use std::time::{Duration, Instant, SystemTime};
    let path = std::env::temp_dir().join(format!("neb-helper-test-{}", std::process::id()));
    let file = std::fs::File::create_new(&path).unwrap();
    let mut limit = HelperLimit { path, next: Instant::now(), count: MAX_HELPERS };
    for cap in [0, 2, 4, 6] {
        std::fs::write(&limit.path, [b'0' + cap]).unwrap();
        assert_eq!(limit.read(), Some(cap));
    }
    for input in ["", "0\n", "3", "8", "x"] {
        std::fs::write(&limit.path, input).unwrap();
        assert_eq!(limit.read(), None);
    }
    std::fs::write(&limit.path, b"0").unwrap();
    assert_eq!(limit.current(), 0);
    file.set_modified(SystemTime::now() - Duration::from_secs(16)).unwrap();
    limit.next = Instant::now();
    assert_eq!(limit.current(), MAX_HELPERS);
    std::fs::remove_file(&limit.path).unwrap();
    assert_eq!(limit.read(), None);
}

#[cfg(test)]
#[test]
fn four_lanes_match_reference_even_at_nonce_wrap() {
    for prefix in [0, 255, 101] {
        let mut a = [0; 41];
        let mut h = [prefix; 80];
        metal_screen::prepare_header(&mut a, (&h[..76]).try_into().unwrap(), true);
        for start in [0, 77, u32::MAX - 2] {
            for rows in [1, 13404, 16384] {
                let (keys, indices) = four(&a, start, rows);
                for lane in 0..4 {
                    h[76..].copy_from_slice(&start.wrapping_add(lane as u32).to_le_bytes());
                    let key = *blake3::hash(&h).as_bytes();
                    assert_eq!(keys.map(|k| k[lane].to_le_bytes()).as_flattened(), &key);
                    assert_eq!(indices.map(|ids| ids[lane]), slot_indices(&key, 0, rows));
                }
            }
        }
    }
}

#[cfg(test)]
pub(super) fn check(
    slots: &mut [&mut MetalScanner; 2],
    h: &[u8; 80],
    target: &[u8; 32],
    expected: &[u32],
    eligible: u32,
) {
    let tables = [Table::new(slots[0]).unwrap(), Table::new(slots[1]).unwrap()];
    let views = tables.each_ref().map(Table::view);
    let mut args = [0; 41];
    metal_screen::prepare_header(&mut args, (&h[..76]).try_into().unwrap(), true);
    let mut hits = Vec::new();
    assert_eq!(cpu(&views, &args, 0, 65539, target, &mut hits), eligible);
    assert_eq!(hits, expected);
}
