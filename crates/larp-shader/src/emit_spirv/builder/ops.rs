use super::*;

pub(in crate::emit_spirv) fn is_void_op(opc: u16) -> bool {
    matches!(
        opc,
        op::STORE
            | op::COPY_MEMORY
            | op::IMAGE_WRITE
            | op::EMIT_VERTEX
            | op::END_PRIMITIVE
            | op::CONTROL_BARRIER
            | op::MEMORY_BARRIER
            | op::ATOMIC_STORE
            | op::KILL
            | op::RETURN
            | op::RETURN_VALUE
            | op::UNREACHABLE
            | op::RAY_QUERY_INITIALIZE_KHR
            | op::RAY_QUERY_TERMINATE_KHR
            | op::RAY_QUERY_GENERATE_INTERSECTION_KHR
            | op::RAY_QUERY_CONFIRM_INTERSECTION_KHR
            | op::SET_MESH_OUTPUTS_EXT
            | op::BEGIN_INVOCATION_INTERLOCK_EXT
            | op::END_INVOCATION_INTERLOCK_EXT
            | op::DEMOTE_TO_HELPER_INVOCATION
    )
}

pub(in crate::emit_spirv) fn for_each_id_operand(opc: u16, len: usize, mut f: impl FnMut(usize)) {
    if is_void_op(opc) {
        match opc {
            op::STORE | op::COPY_MEMORY => {
                if len > 1 {
                    f(1);
                }
                if len > 2 {
                    f(2);
                }
            }
            op::IMAGE_WRITE => {
                for k in 1..len.min(4) {
                    f(k);
                }
                for k in 5..len {
                    f(k);
                }
            }
            op::EMIT_VERTEX
            | op::END_PRIMITIVE
            | op::KILL
            | op::RETURN
            | op::UNREACHABLE
            | op::BEGIN_INVOCATION_INTERLOCK_EXT
            | op::END_INVOCATION_INTERLOCK_EXT
            | op::DEMOTE_TO_HELPER_INVOCATION => {}
            _ => {
                for k in 1..len {
                    f(k);
                }
            }
        }
        return;
    }
    match opc {
        op::EXT_INST => {
            for k in 5..len {
                f(k);
            }
        }
        op::FUNCTION_CALL => {
            for k in 4..len {
                f(k);
            }
        }
        op::LOAD | op::ARRAY_LENGTH | op::COMPOSITE_EXTRACT => {
            if len > 3 {
                f(3);
            }
        }
        op::VECTOR_SHUFFLE | op::COMPOSITE_INSERT => {
            if len > 3 {
                f(3);
            }
            if len > 4 {
                f(4);
            }
        }
        op::IMAGE_SAMPLE_IMPLICIT_LOD
        | op::IMAGE_SAMPLE_EXPLICIT_LOD
        | op::IMAGE_SAMPLE_PROJ_IMPLICIT_LOD
        | op::IMAGE_SAMPLE_PROJ_EXPLICIT_LOD
        | op::IMAGE_FETCH
        | op::IMAGE_READ => {
            for k in 3..len.min(5) {
                f(k);
            }
            for k in 6..len {
                f(k);
            }
        }
        op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD
        | op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD
        | op::IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD
        | op::IMAGE_SAMPLE_PROJ_DREF_EXPLICIT_LOD
        | op::IMAGE_GATHER
        | op::IMAGE_DREF_GATHER => {
            for k in 3..len.min(6) {
                f(k);
            }
            for k in 7..len {
                f(k);
            }
        }
        op::GROUP_NON_UNIFORM_BALLOT_BIT_COUNT
        | op::GROUP_NON_UNIFORM_I_ADD..=op::GROUP_NON_UNIFORM_LOGICAL_XOR => {
            if len > 3 {
                f(3);
            }
            for k in 5..len {
                f(k);
            }
        }
        _ => {
            for k in 3..len {
                f(k);
            }
        }
    }
}
