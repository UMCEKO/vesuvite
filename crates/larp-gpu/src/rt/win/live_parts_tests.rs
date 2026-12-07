use super::live_parts;

#[test]
fn live_parts_keeps_entry_arrays_aligned_and_filters_optional_holds() {
    let buffers = [1u8, 2, 3, 4];
    let leases = [10u8];
    let spans = [20u8];
    let ranges = [30u8, 40];
    let items = [
        (
            true,
            0x01,
            0x101,
            99,
            &buffers[0],
            Some(&leases[0]),
            Some(&spans[0]),
            Some(&ranges[0]),
        ),
        (false, 0x10, 0x110, 1, &buffers[1], None, None, None),
        (
            false,
            0x20,
            0x220,
            2,
            &buffers[2],
            Some(&leases[0]),
            None,
            Some(&ranges[0]),
        ),
        (
            false,
            0x30,
            0x330,
            3,
            &buffers[3],
            None,
            Some(&spans[0]),
            Some(&ranges[1]),
        ),
    ];
    let (table, offsets, buffers, leases, spans, ranges) = live_parts(items, 3);
    assert_eq!(table, [0x10, 0x110, 0x20, 0x220, 0x30, 0x330]);
    assert_eq!(offsets, [1, 2, 3]);
    assert_eq!(buffers, [2, 3, 4]);
    assert_eq!(leases, [10]);
    assert_eq!(spans, [20]);
    assert_eq!(ranges, [30, 40]);
}

#[test]
fn triangles_shader_hoists_transform_loads_and_compiles() {
    use super::{D3DCompile, ID3DBlob, PCSTR, TRIANGLES, s};

    let loop_pos = TRIANGLES.find("for (uint t = id.x;").expect("triangle loop present");
    let (before_loop, in_loop) = TRIANGLES.split_at(loop_pos);
    assert!(before_loop.contains("if (transform != 0u && id.x < triangles)"));
    assert_eq!(before_loop.matches("tf.Load4(").count(), 3);
    assert_eq!(in_loop.matches("tf.Load4(").count(), 0);

    // Compile the built-in cs_5_1 shader via D3DCompile to verify syntax and
    // register bindings without needing a GPU device.
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: static source string and entry/target literals live for the call.
    let res = unsafe {
        D3DCompile(
            TRIANGLES.as_ptr().cast(),
            TRIANGLES.len(),
            PCSTR::null(),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    assert!(res.is_ok(), "TRIANGLES shader failed to compile: {res:?}");
    let blob = code.expect("compiled DXBC blob");
    // SAFETY: valid COM blob returned by D3DCompile.
    assert!(unsafe { blob.GetBufferSize() } > 0);
}
