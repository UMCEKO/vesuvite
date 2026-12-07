use super::*;

pub fn translate_spirv(container: &[u8]) -> Result<SpirvShader, ShaderError> {
    translate_spirv_with_options(container, &SpirvOptions::default())
}

pub fn translate_spirv_quad_masked(container: &[u8]) -> Result<SpirvShader, ShaderError> {
    let opts = SpirvOptions {
        quad_mask: true,
        ..SpirvOptions::default()
    };
    translate_spirv_with_options(container, &opts)
}

pub fn translate_spirv_with_options(
    container: &[u8],
    opts: &SpirvOptions,
) -> Result<SpirvShader, ShaderError> {
    let c = Container::parse(container)?;
    let native = crate::emit::translated_program(&c)?;
    let p = crate::spill::build(&native)?;
    if let Some(q) = sites::substituted(&c, &native, &p)
        && let Ok(shader) = translate_spirv_built(&c, &native, &q, opts)
    {
        return Ok(shader);
    }
    translate_spirv_built(&c, &native, &p, opts)
}

pub(super) fn translate_spirv_built(
    c: &Container,
    native: &NativeProgram,
    p: &Program,
    opts: &SpirvOptions,
) -> Result<SpirvShader, ShaderError> {
    if native.stage != HwStage::Ps {
        return crate::structure::without_live_quads(|| {
            translate_spirv_structured(c, native, p, opts)
        });
    }
    match translate_spirv_structured(c, native, p, opts) {
        Err(_) if !crate::structure::live_quad_sources(p).is_empty() => {
            crate::structure::without_live_quads(|| translate_spirv_structured(c, native, p, opts))
        }
        r => r,
    }
}

pub(super) fn translate_spirv_structured(
    c: &Container,
    native: &NativeProgram,
    p: &Program,
    opts: &SpirvOptions,
) -> Result<SpirvShader, ShaderError> {
    let st = crate::structure::structure(p);
    let res = crate::resource::track(p, &native.layout, native.stage, st.as_ref().ok())?;
    let io = crate::io::raise(p, native)?;
    let st = st?;
    crate::ir::with_gone(by_hash::stripped_gone(c), || {
        let _rules = by_hash::enter(by_hash::rules(c));
        let _hash = by_hash::enter_hash(by_hash::hash(c));
        let _lowering = by_hash::enter_lowering(by_hash::lowering(c));
        emit_spirv_with_retries(c, native, p, &st, &io, &res, opts)
    })
}
