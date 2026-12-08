// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// cynsb_reconstruct: world positions of every (visual vertex, body).
//   u_v = B_v q                       (FP16 visual basis, FP32 accumulation)
//       + sum_a w_a r[tet_a]          (residual of the simulation vertices, cynsb_residual)
//   x_v = c + R (Xbar_v + u_v)
// One thread per vertex, one dispatch row per body. CPU reference:
// cynsb::EmbeddedVisualMesh::reconstruct.

import cynsb;

[[vk::binding(0, 0)]] StructuredBuffer<CynsbBody> gBodies;
[[vk::binding(1, 0)]] StructuredBuffer<float> gLatent;       // per body: q[stride] then qhat[stride]
[[vk::binding(2, 0)]] StructuredBuffer<uint> gBasis;         // FP16 pairs, (v, axis, k)
[[vk::binding(3, 0)]] StructuredBuffer<CynsbVertex> gVertices;
[[vk::binding(4, 0)]] StructuredBuffer<float4> gResidual;    // [body * simCount + i]
[[vk::binding(5, 0)]] RWStructuredBuffer<float4> gPositions; // [body * vertexCount + v]

[[vk::push_constant]] ConstantBuffer<CynsbReconstructPC> pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    const uint v = tid.x;
    const uint body = tid.y;
    if (v >= pc.vertexCount || body >= pc.bodyCount) {
        return;
    }
    const uint stride = pc.latentStride;
    const uint latentBase = body * stride * 2u;

    float q[CYNSB_MAX_LATENT];
    for (uint k = 0u; k < CYNSB_MAX_LATENT; ++k) {
        q[k] = k < stride ? gLatent[latentBase + k] : 0.0;
    }

    float3 u = float3(0.0, 0.0, 0.0);
    const uint words = stride >> 1u;
    [ForceUnroll]
    for (uint a = 0u; a < 3u; ++a) {
        const uint base = (v * 3u + a) * words;
        float acc = 0.0;
        for (uint p = 0u; p < words; ++p) {
            const uint w = gBasis[base + p];
            acc += f16tof32(w & 0xFFFFu) * q[p * 2u];
            acc += f16tof32(w >> 16u) * q[p * 2u + 1u];
        }
        u[a] = acc;
    }

    const CynsbVertex vx = gVertices[v];
    if (pc.residual != 0u) {
        const uint rb = body * pc.simCount;
        u += gResidual[rb + vx.tet.x].xyz * vx.weights.x;
        u += gResidual[rb + vx.tet.y].xyz * vx.weights.y;
        u += gResidual[rb + vx.tet.z].xyz * vx.weights.z;
        u += gResidual[rb + vx.tet.w].xyz * vx.weights.w;
    }

    const CynsbBody b = gBodies[body];
    const float3 x = b.position.xyz + cynsbQuatRotate(b.rotation, vx.restLocal.xyz + u);
    gPositions[body * pc.vertexCount + v] = float4(x, 1.0);
}
