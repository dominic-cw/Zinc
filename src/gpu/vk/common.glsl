// Shared by every Vulkan kernel. A kernel keeps its CUDA twin's name (glslc -DK_<name>) and
// parameters: the push-constant block, pointers as uint64_t device addresses. A CUDA block is
// a workgroup (size from specialization constants 0-2); a warp is 32 lanes of a subgroup
// (the HAL asks for 32-lane subgroups, else they are 64 and reductions use clusters of 32).
// (each .comp starts with #version 460, then includes this)
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_clustered : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_shuffle_relative : require
#extension GL_KHR_shader_subgroup_ballot : require
#ifdef DOT
#extension GL_EXT_integer_dot_product : require
#endif

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;
layout(constant_id = 3) const uint SMEM = 1; // dynamic shared memory, in 4-byte words

layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer F32x4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer U32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer I32 { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer U32x2 { uvec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer U32x4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer I32x4 { ivec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer U16 { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer F16 { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 1) buffer U8 { uint8_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 1) buffer I8 { int8_t v[]; };

#define PC layout(push_constant) uniform PCs
#define ptr uint64_t
#define BID gl_WorkGroupID
#define TID gl_LocalInvocationID
#define BDIM gl_WorkGroupSize
#define GDIM gl_NumWorkGroups
#define GIDX (BID.x * BDIM.x + TID.x)
#define sync() barrier()

float bf(uint b) { return uintBitsToFloat(b << 16); }
float hf(uint b) { return unpackHalf2x16(b).x; }
float sigm(float x) { return 1.f / (1.f + exp(-x)); }
float siluf(float x) { return x * sigm(x); }
float warpSum(float v) { return subgroupClusteredAdd(v, 32); }
int warpSumI(int v) { return subgroupClusteredAdd(v, 32); }
float warpMax(float v) { return subgroupClusteredMax(v, 32); }

// 4 signed bytes of a and b, dotted, plus c (dp4a)
int dp4a(int a, int b, int c) {
#ifdef DOT
    return dotPacked4x8EXT(a, b) + c;
#else
    ivec4 x = ivec4(a << 24, a << 16, a << 8, a) >> 24, y = ivec4(b << 24, b << 16, b << 8, b) >> 24;
    return c + x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
#endif
}

// sum over the workgroup (a multiple of 32 invocations, at most 1024)
shared float bs_part[32];
float blockSum(float v) {
    uint t = TID.x, n = BDIM.x * BDIM.y;
    v = warpSum(v);
    if ((t & 31) == 0) bs_part[t / 32] = v;
    barrier();
    float s = t < (n + 31) / 32 ? bs_part[t] : 0.f;
    if (t < 32) s = warpSum(s);
    if (t == 0) bs_part[0] = s;
    barrier();
    float r = bs_part[0];
    barrier();
    return r;
}
