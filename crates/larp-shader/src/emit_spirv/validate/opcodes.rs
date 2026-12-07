use super::*;

pub(super) fn result_type_and_id(opcode: u16, operands: &[u32]) -> (Option<SpvId>, Option<SpvId>) {
    match opcode {
        op::NOP
        | op::SOURCE_CONTINUED
        | op::SOURCE
        | op::SOURCE_EXTENSION
        | op::NAME
        | op::MEMBER_NAME
        | op::LINE
        | OP_NO_LINE
        | OP_MODULE_PROCESSED
        | op::EXTENSION
        | op::MEMORY_MODEL
        | op::ENTRY_POINT
        | op::EXECUTION_MODE
        | OP_EXECUTION_MODE_ID
        | op::CAPABILITY
        | OP_TYPE_FORWARD_POINTER
        | op::FUNCTION_END
        | op::STORE
        | op::COPY_MEMORY
        | OP_COPY_MEMORY_SIZED
        | op::DECORATE
        | op::MEMBER_DECORATE
        | op::GROUP_DECORATE
        | op::GROUP_MEMBER_DECORATE
        | OP_DECORATE_ID
        | OP_DECORATE_STRING
        | OP_MEMBER_DECORATE_STRING
        | op::IMAGE_WRITE
        | op::EMIT_VERTEX
        | op::END_PRIMITIVE
        | OP_EMIT_STREAM_VERTEX
        | OP_END_STREAM_PRIMITIVE
        | op::CONTROL_BARRIER
        | op::MEMORY_BARRIER
        | op::ATOMIC_STORE
        | op::LOOP_MERGE
        | op::SELECTION_MERGE
        | op::BRANCH
        | op::BRANCH_CONDITIONAL
        | op::SWITCH
        | op::KILL
        | op::RETURN
        | op::RETURN_VALUE
        | op::UNREACHABLE
        | OP_LIFETIME_START
        | OP_LIFETIME_STOP
        | op::RAY_QUERY_INITIALIZE_KHR
        | op::RAY_QUERY_TERMINATE_KHR
        | op::RAY_QUERY_GENERATE_INTERSECTION_KHR
        | op::RAY_QUERY_CONFIRM_INTERSECTION_KHR
        | op::SET_MESH_OUTPUTS_EXT
        | op::BEGIN_INVOCATION_INTERLOCK_EXT
        | op::END_INVOCATION_INTERLOCK_EXT
        | op::DEMOTE_TO_HELPER_INVOCATION
        | OP_TERMINATE_INVOCATION => (None, None),
        op::STRING
        | op::EXT_INST_IMPORT
        | op::DECORATION_GROUP
        | op::LABEL
        | 19..=38
        | op::TYPE_RAY_QUERY_KHR
        | op::TYPE_ACCELERATION_STRUCTURE_KHR => (None, operands.first().copied()),
        _ => (operands.first().copied(), operands.get(1).copied()),
    }
}

pub(super) fn module_section(opcode: u16) -> Option<u8> {
    match opcode {
        op::CAPABILITY => Some(0),
        op::EXTENSION => Some(1),
        op::EXT_INST_IMPORT => Some(2),
        op::MEMORY_MODEL => Some(3),
        op::ENTRY_POINT => Some(4),
        op::EXECUTION_MODE | OP_EXECUTION_MODE_ID => Some(5),
        op::STRING | op::SOURCE_EXTENSION | op::SOURCE | op::SOURCE_CONTINUED => Some(6),
        op::NAME | op::MEMBER_NAME => Some(7),
        OP_MODULE_PROCESSED => Some(8),
        op::DECORATE
        | op::MEMBER_DECORATE
        | op::DECORATION_GROUP
        | op::GROUP_DECORATE
        | op::GROUP_MEMBER_DECORATE
        | OP_DECORATE_ID
        | OP_DECORATE_STRING
        | OP_MEMBER_DECORATE_STRING => Some(9),
        19..=52
        | op::TYPE_RAY_QUERY_KHR
        | op::TYPE_ACCELERATION_STRUCTURE_KHR
        | op::VARIABLE
        | op::UNDEF
        | op::LINE
        | OP_NO_LINE => Some(10),
        op::FUNCTION => Some(11),
        _ => None,
    }
}
