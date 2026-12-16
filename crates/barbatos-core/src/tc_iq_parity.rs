//! CPU models only. Share codebook data, not CUDA execution or fast exp semantics.
fn grid(name: &str, n: usize) -> Vec<u64> {
    let body = include_str!("../../../cuda/src/dsv41_iq_moe.cu")
        .split_once(name)
        .unwrap()
        .1
        .split_once('{')
        .unwrap()
        .1
        .split_once('}')
        .unwrap()
        .0;
    let v: Vec<_> = body
        .split("0x")
        .skip(1)
        .map(|s| {
            u64::from_str_radix(
                s.split(|c: char| !c.is_ascii_hexdigit()).next().unwrap(),
                16,
            )
            .unwrap()
        })
        .collect();
    assert_eq!(v.len(), n);
    v
}
fn next(s: &mut u32) -> usize {
    *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
    (*s >> 8) as usize
}
fn finish(t: usize, a: i32, b: i32, l: i32, h: i32) -> f32 {
    match t {
        16 => ((a + b) * l / 8) as f32,
        17 | 22 => ((a * l + b * h + (a + b) / 2) / 4) as f32,
        _ => (a * l + b * h) as f32 * 0.125,
    }
}
#[test]
fn signed_rounding() {
    assert_eq!(finish(17, -3, 0, 2, 15), -1.);
    assert_eq!(finish(22, 0, -3, 2, 15), -11.);
    assert_eq!(finish(16, -1, 0, 7, 0), 0.);
}
fn reduce(mut x: [f32; 32]) -> f32 {
    for m in [16, 8, 4, 2, 1] {
        for i in 0..m {
            x[i] += x[i + m];
        }
    }
    x[0]
}
#[test]
fn packed_blocks_and_lane_order() {
    let mut seed = 1234;
    for (t, name, n, size) in [
        (16, "iq2xxs_grid[", 256, 66),
        (17, "iq2xs_grid[", 512, 74),
        (22, "iq2s_grid[", 1024, 82),
        (19, "iq1s_grid_gpu[", 2048, 50),
        (29, "iq1s_grid_gpu[", 2048, 56),
    ] {
        let table = grid(name, n);
        for _ in 0..64 {
            let mut terms = [0f32; 160];
            let mut lanes = [[0f32; 4]; 8];
            for block in 0..20 {
                let mut raw: Vec<u8> = (0..size).map(|_| next(&mut seed) as u8).collect();
                // Positive normal binary16, varying mantissa.
                let bits = 0x1800 | next(&mut seed) % 1024;
                if t == 29 {
                    for i in 0..4 {
                        let j = 49 + 2 * i;
                        raw[j] = (raw[j] & 15) | (((bits >> (4 * i)) as u8) << 4);
                    }
                } else {
                    raw[..2].copy_from_slice(&(bits as u16).to_le_bytes());
                }
                let word = |i: usize| u16::from_le_bytes([raw[i], raw[i + 1]]) as usize;
                let base = if t == 29 {
                    (0..4).map(|i| (word(48 + 2 * i) >> 12) << (4 * i)).sum()
                } else {
                    word(0)
                };
                assert_eq!(base, bits);
                let d = (1024 + (base & 1023)) as f32 / 524288.;
                for q in 0..8 {
                    let meta = match t {
                        16 => word(6 + 8 * q) | (word(8 + 8 * q) << 16),
                        19 => word(34 + 2 * q),
                        29 => word(48 + 2 * (q / 2)) >> (6 * (q % 2)),
                        _ => raw[size - 8 + q] as usize,
                    };
                    let (l, h) = match t {
                        16 => (1 + 2 * (meta >> 28), 0),
                        19 => (1 + 2 * ((meta >> 12) & 7), 1 + 2 * ((meta >> 12) & 7)),
                        29 => (1 + 2 * (meta & 7), 1 + 2 * ((meta >> 3) & 7)),
                        _ => (meta & 15, meta >> 4),
                    };
                    let (l, h) = (l as i32, h as i32);
                    let mut scalar = [0i32; 2];
                    let mut staged = [0i8; 32];
                    let mut x = [0i8; 32];
                    for j in 0..4 {
                        let g = 4 * q + j;
                        let (id, sign) = match t {
                            16 => (raw[2 + 8 * q + j] as usize, (meta >> (7 * j)) & 127),
                            17 => (word(2 + 2 * g) & 511, word(2 + 2 * g) >> 9),
                            22 => (
                                raw[2 + g] as usize
                                    | (((raw[66 + q] as usize >> (2 * j)) & 3) << 8),
                                raw[34 + g] as usize,
                            ),
                            19 => (
                                raw[2 + g] as usize | (((meta >> (3 * j)) & 7) << 8),
                                meta >> 15,
                            ),
                            _ => {
                                let a = raw[32 + g / 2] as usize >> (4 * (g % 2));
                                (raw[g] as usize | ((a & 7) << 8), (a >> 3) & 1)
                            }
                        };
                        let code = table[id];
                        let mask = if t == 16 || t == 17 {
                            sign | (((sign.count_ones() % 2) as usize) << 7)
                        } else {
                            sign
                        };
                        for i in 0..8 {
                            let k = j * 8 + i;
                            x[k] = match q {
                                0 => -128,
                                1 => 127,
                                _ => next(&mut seed) as i8,
                            };
                            let byte = code.to_le_bytes()[i % 4];
                            let (ref_w, w) = if n == 2048 {
                                let v = ((code >> (8 * (i % 4) + 4 * (i / 4))) & 15) as i32;
                                let nib = if i < 4 { byte & 15 } else { byte >> 4 };
                                (
                                    (v - 1) * 8 + if sign == 0 { 1 } else { -1 },
                                    nib as i32 * 8 - if sign == 0 { 7 } else { 9 },
                                )
                            } else {
                                let neg = if i == 7 && t != 22 {
                                    sign.count_ones() % 2 != 0
                                } else {
                                    sign & (1 << i) != 0
                                };
                                let mag = ((code >> (8 * i)) & 255) as i32;
                                let z = code.to_le_bytes()[i] as i32;
                                (
                                    if neg { -mag } else { mag },
                                    if mask & (1 << i) != 0 { -z } else { z },
                                )
                            };
                            assert_eq!(ref_w, w);
                            staged[k] = i8::try_from(w).unwrap();
                            scalar[j / 2] += ref_w * x[k] as i32;
                        }
                    }
                    let dot = |half: usize| {
                        (0..16)
                            .map(|i| {
                                let k = half * 16 + i;
                                staged[k] as i32 * x[k] as i32
                            })
                            .sum::<i32>()
                    };
                    let (a, b) = (dot(0), dot(1));
                    assert_eq!([a, b], scalar);
                    let [u, v] = scalar;
                    let expected = match t {
                        16 => (((u + v) * l) as f64 / 8.).trunc() as i32 as f32,
                        17 | 22 => (((u * l + v * h) as f64 + ((u + v) as f64 / 2.).trunc()) / 4.)
                            .trunc() as i32 as f32,
                        _ => u as f32 / 8. * l as f32 + v as f32 / 8. * h as f32,
                    };
                    let ds = (next(&mut seed) % 127 + 1) as f32 / 8192.;
                    let scale = if t == 19 { d * l as f32 * ds } else { d * ds };
                    let got = if t == 19 {
                        scale * finish(t, a, b, 1, 1)
                    } else {
                        scale * finish(t, a, b, l, h)
                    };
                    let z = block * 8 + q;
                    terms[z] = d * ds * expected;
                    assert_eq!(terms[z].to_bits(), got.to_bits(), "type {t} term {z}");
                    lanes[z % 8][z % 32 / 8] += got;
                }
            }
            let mut sums = [0.; 32];
            for i in 0..160 {
                sums[i % 32] += terms[i];
            }
            let mut warp = lanes.map(|[a, b, c, d]| (a + c) + (b + d));
            for m in [4, 2, 1] {
                for i in 0..m {
                    warp[i] += warp[i + m];
                }
            }
            assert_eq!(reduce(sums).to_bits(), warp[0].to_bits());
        }
    }
}
#[test]
fn fragment_one_hot() {
    for hot in 0..32 {
        let mut out = [[0; 8]; 16];
        for lane in 0..32 {
            let g = lane / 4;
            let u = lane % 4;
            for r in [g, g + 8] {
                for col in [2 * u, 2 * u + 1] {
                    for word in 0..8 {
                        let al = 4 * (r % 8) + word % 4;
                        let bl = 4 * col + word % 4;
                        for byte in 0..4 {
                            let k = 4 * (al % 4) + 16 * (word / 4) + byte;
                            let b = 4 * (bl % 4) + 16 * (word / 4) + byte;
                            if k == hot {
                                out[r][col] += (1 + al / 4 + 8 * (r / 8)) * (1 + bl / 4 + 8 * b);
                            }
                        }
                    }
                }
            }
        }
        for r in 0..16 {
            for c in 0..8 {
                assert_eq!(out[r][c], (1 + r) * (1 + c + 8 * hot));
            }
        }
    }
}
#[test]
fn shuffled_tile_and_tail_scatter() {
    let mut seed = 73;
    for n in (0..=33).chain([63, 64, 127, 128, 255, 256]) {
        let mut pairs: Vec<_> = (0..1536).collect();
        for i in 0..n {
            let j = i + next(&mut seed) % (1536 - i);
            pairs.swap(i, j);
        }
        let mut seen = [false; 1538];
        let mut tiles = 0;
        for chunk in pairs[..n].chunks(8) {
            if chunk.len() == 8 {
                tiles += 1;
            }
            for &pair in chunk {
                assert!(!std::mem::replace(&mut seen[pair + 1], true));
                let mut reference = [0f32; 32];
                let mut actual = reference;
                for j in 0..32 {
                    let project = |salt: usize| {
                        let terms: [f32; 32] = std::array::from_fn(|k| {
                            (((pair / 6 + 1) * (j + 3) * (k + salt) % 257) as f32 - 128.) / 32.
                        });
                        let mut tree = terms.to_vec();
                        while tree.len() > 1 {
                            let rhs = tree.split_off(tree.len() / 2);
                            for (a, b) in tree.iter_mut().zip(rhs) {
                                *a += b;
                            }
                        }
                        let v = reduce(terms);
                        assert_eq!(tree[0].to_bits(), v.to_bits());
                        (tree[0], v)
                    };
                    let (g, a) = project(3);
                    let (u, b) = project(17);
                    let g = if g > 7. { 7. } else { g };
                    let a = a.min(7.);
                    reference[j] = g / (1. + (-g).exp()) * u.max(-7.).min(7.);
                    actual[j] = a / (1. + (-a).exp()) * b.clamp(-7., 7.);
                    assert_eq!(reference[j].to_bits(), actual[j].to_bits());
                }
                let d = reference.iter().map(|x| x.abs()).fold(0f32, f32::max) / 127.;
                let scale = actual.map(f32::abs).into_iter().reduce(f32::max).unwrap() / 127.;
                assert_eq!(
                    reference.map(|x| (x / d).round() as i8),
                    actual.map(|x| (x / scale).round().clamp(-127., 127.) as i8)
                );
            }
        }
        assert_eq!(tiles, n / 8);
        assert!(!seen[0] && !seen[1537]);
        for i in 0..1536 {
            assert_eq!(seen[i + 1], pairs[..n].contains(&i));
        }
    }
}
