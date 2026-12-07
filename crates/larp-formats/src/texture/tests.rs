use super::*;

#[test]
fn thick_3d_mip_chain_shrinks_and_round_trips() {
    // 64KB SW_64KB_S (9), RGBA8 (4 BPE), 128x128x64 full mip chain.
    let tex = Texture::new(&TextureDesc {
        dimension: Dimension::Tex3d,
        width: 128,
        height: 128,
        depth_or_array: 64,
        mips: 0,
        format: 28,
        samples: 1,
        swizzle: Swizzle(9),
    })
    .unwrap();
    let l = &tex.planes[0].layout;
    assert!(l.thick);
    assert_eq!(l.block, [32, 32, 16]);
    assert_eq!(l.first_tail_mip, 3);
    // Expected per-mip byte sizes:
    // mip 2 (32x32x16): 64 KB at 64 KB
    // mip 1 (64x64x32): 512 KB at 128 KB
    // mip 0 (128x128x64): 4096 KB at 640 KB; total = 4736 KB
    assert_eq!(l.mips[2].offset, 64 * 1024);
    assert_eq!(l.mips[1].offset, 128 * 1024);
    assert_eq!(l.mips[0].offset, 640 * 1024);
    assert_eq!(l.size, 4736 * 1024);

    // Verify distinct offsets and valid tail base offset matching Layout::offset.
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    let mut tiled = vec![0u8; l.size as usize];
    for mip in 0..l.mips.len() as u32 {
        let m = &l.mips[mip as usize];
        if let Some(t) = m.tail {
            assert_eq!(u64::from(t.offset), l.offset(mip, 0, 0, 0).unwrap());
        } else {
            let end = m.offset
                + u64::from(m.pitch) * u64::from(m.rows) * u64::from(m.depth_pitch) * 4;
            ranges.push((m.offset, end));
        }
        let row_pitch = m.width as usize * 4;
        let depth_pitch = m.height as usize * row_pitch;
        let linear_len = m.depth as usize * depth_pitch;
        let src: Vec<u8> = (0..linear_len)
            .map(|i| ((i as u32 + mip * 17) & 0xff) as u8)
            .collect();
        l.tile(&mut tiled, mip, 0, &src, row_pitch, depth_pitch)
            .unwrap();
        let mut roundtrip = vec![0u8; linear_len];
        l.detile(&tiled, mip, 0, &mut roundtrip, row_pitch, depth_pitch)
            .unwrap();
        assert_eq!(roundtrip, src, "mip {mip} 3D round-trip mismatch");
    }
    ranges.sort_by_key(|r| r.0);
    for w in ranges.windows(2) {
        assert!(w[0].1 <= w[1].0, "overlapping mips: {:?} vs {:?}", w[0], w[1]);
    }
    assert!(ranges.iter().all(|&(start, _)| start >= l.alignment));
}

#[test]
fn thick_3d_tall_depth_does_not_enter_tail_too_early() {
    // 16x16x64 with block [32, 32, 16]: width/height fit in tail_max [16, 32, 16],
    // but depth=64 > fixed[2]=16 at mip 0 and depth=32 > 16 at mip 1.
    // Only mip 2 (4x4x16) and smaller can enter the tail.
    let tex = Texture::new(&TextureDesc {
        dimension: Dimension::Tex3d,
        width: 16,
        height: 16,
        depth_or_array: 64,
        mips: 0,
        format: 28,
        samples: 1,
        swizzle: Swizzle(9),
    })
    .unwrap();
    let l = &tex.planes[0].layout;
    assert_eq!(l.first_tail_mip, 2);
    assert!(l.mips[0].tail.is_none());
    assert!(l.mips[1].tail.is_none());
    assert!(l.mips[2].tail.is_some());
}

#[test]
fn block_log2_matches_block_and_tile_detile_round_trips() {
    for (dim, swizzle, bpe, width, height, depth) in [
        (Dimension::Tex2d, Swizzle::LINEAR, 4, 37, 19, 1),
        (Dimension::Tex2d, Swizzle::SW_64KB_S, 4, 128, 64, 1),
        (Dimension::Tex2d, Swizzle::SW_64KB_D, 16, 64, 32, 1),
        (Dimension::Tex3d, Swizzle::SW_64KB_S, 4, 32, 16, 12),
    ] {
        let layout = Layout::new(&Desc {
            dimension: dim,
            width,
            height,
            depth,
            mips: 2,
            element_bytes: bpe,
            block: 1,
            samples: 1,
            swizzle,
        })
        .unwrap();
        for i in 0..3 {
            assert_eq!(1u32 << layout.block_log2[i], layout.block[i]);
        }
        let row_pitch = width as usize * bpe as usize;
        let depth_pitch = row_pitch * height as usize;
        let linear: Vec<u8> = (0..(depth_pitch * depth as usize))
            .map(|i| ((i * 31 + 7) & 0xff) as u8)
            .collect();
        let mut tiled = vec![0u8; layout.size as usize];
        layout.tile(&mut tiled, 0, 0, &linear, row_pitch, depth_pitch).unwrap();
        let mut round = vec![0u8; linear.len()];
        layout.detile(&tiled, 0, 0, &mut round, row_pitch, depth_pitch).unwrap();
        assert_eq!(round, linear);
    }
}
