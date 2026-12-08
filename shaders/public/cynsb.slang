// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// Public Slang module of CyNSB (Cy Neural Soft-Body).
// Usage in engine shaders (e.g. to evaluate a deformed vertex directly in a vertex shader):
//   import cynnl;   // only when the residual decoder is evaluated (cynnlEvalInlineFp16)
//   import cynsb;
//
// Compiled with: -profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name
// Layouts mirror include/cynsb/vk/vk_session.hpp (scalar layout).

module cynsb;

public static const uint CYNSB_MAX_LATENT = 48u;
public static const uint CYNSB_GROUP_SIZE = 64u;

// Per-body rigid frame: x_world = position.xyz + rotate(rotation, x_body).
// Mirrors cynsb::vk::GpuBody (32 bytes).
public struct CynsbBody {
    public float4 position;   // xyz = world centre of mass, w unused
    public float4 rotation;   // unit quaternion (x, y, z, w)
};

// Per visual vertex static data. Mirrors cynsb::vk::GpuVertex (48 bytes).
public struct CynsbVertex {
    public float4 restLocal;  // xyz = body-frame rest position (X - restCom), w unused
    public uint4 tet;         // the 4 simulation vertices of the embedding tet
    public float4 weights;    // barycentric weights
};

// Per simulation vertex network input. Mirrors cynsb::vk::GpuSimVertex (16 bytes).
public struct CynsbSimVertex {
    public float4 xhat;       // xyz = normalized network position, w = 1 movable / 0 anchored
};

// Push constants of cynsb_residual. Mirrors cynsb::vk::detail::ResidualPC (32 bytes).
public struct CynsbResidualPC {
    public uint simCount;
    public uint bodyCount;
    public uint latentDim;
    public uint latentStride;
    public float residualScale;
    public uint networkId;
    public uint pad0;
    public uint pad1;
};

// Push constants of cynsb_reconstruct. Mirrors cynsb::vk::detail::ReconstructPC (32 bytes).
public struct CynsbReconstructPC {
    public uint vertexCount;
    public uint bodyCount;
    public uint latentStride;  // d rounded up to even (FP16 pairs), also the q / qhat stride
    public uint simCount;
    public uint residual;      // 1 = add the interpolated simulation-vertex residual
    public uint pad0;
    public uint pad1;
    public uint pad2;
};

// Push constants of cynsb_normals. Mirrors cynsb::vk::detail::NormalsPC (16 bytes).
public struct CynsbNormalsPC {
    public uint vertexCount;
    public uint bodyCount;
    public uint pad0;
    public uint pad1;
};

// v rotated by the unit quaternion q (x, y, z, w): v + 2 w (u x v) + 2 u x (u x v).
public float3 cynsbQuatRotate(float4 q, float3 v) {
    const float3 u = q.xyz;
    const float3 t = 2.0 * cross(u, v);
    return v + q.w * t + cross(u, t);
}

// Element k of an FP16 row stored as packed pairs (low half = even k).
public float cynsbUnpackHalf(uint packed, uint k) {
    return f16tof32((k & 1u) != 0u ? (packed >> 16u) : (packed & 0xFFFFu));
}
