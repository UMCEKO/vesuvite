#version 460
#extension GL_EXT_samplerless_texture_functions : require

layout(set = 0, binding = 0) uniform texture2DArray src_depth;
layout(push_constant) uniform Push { ivec2 delta; } pc;

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy) + pc.delta;
    gl_FragDepth = texelFetch(src_depth, ivec3(p, 0), 0).r;
}
