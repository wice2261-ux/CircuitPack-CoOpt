//! Protocol v2 canonical UTF-8 JSON digest, including Python's comma spacing.
// SHA-256 (FIPS 180-4) for offline builds without a platform crypto dependency.
pub(crate) fn sha256(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0xfc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x6ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut bytes = data.to_vec();
    bytes.push(128);
    while bytes.len() % 64 != 56 {
        bytes.push(0)
    }
    bytes.extend_from_slice(&(8 * data.len() as u64).to_be_bytes());
    for block in bytes.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, b) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes(b.try_into().unwrap())
        }
        for i in 16..64 {
            let (x, y) = (w[i - 15], w[i - 2]);
            let s = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let t = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s)
                .wrapping_add(w[i - 7])
                .wrapping_add(t);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for i in 0..64 {
            let x = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let y = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let t = h
                .wrapping_add(x)
                .wrapping_add((e & f) ^ (!e & g))
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let u = y.wrapping_add((a & b) ^ (a & c) ^ (b & c));
            [a, b, c, d, e, f, g, h] = [t.wrapping_add(u), a, b, c, d.wrapping_add(t), e, f, g]
        }
        for (slot, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(v)
        }
    }
    state.iter().map(|v| format!("{v:08x}")).collect()
}
pub fn signature(kind: &str, net: &str, layers: &[i64], bounds: [f64; 4]) -> String {
    with_resources(kind, net, layers, bounds, "", &Default::default())
}
pub fn with_resources(
    kind: &str,
    net: &str,
    layers: &[i64],
    bounds: [f64; 4],
    constraint: &str,
    blockers: &std::collections::BTreeSet<String>,
) -> String {
    let mut ids = layers.to_vec();
    ids.sort_unstable();
    ids.dedup();
    let extra = if !constraint.is_empty() || !blockers.is_empty() {
        let ids = blockers
            .iter()
            .map(|id| serde_json::json!(id).to_string())
            .collect::<Vec<_>>()
            .join(", ");
        format!(", {}, [{ids}]", serde_json::json!(constraint))
    } else {
        String::new()
    };
    let json = format!(
        "[{}, [{}], {:?}, {:?}{extra}]",
        serde_json::json!(kind),
        serde_json::json!(net),
        ids,
        bounds.map(|x| x.floor() as i64)
    );
    sha256(json.as_bytes())
}
#[test]
fn known_digest() {
    assert_eq!(
        sha256(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
}
