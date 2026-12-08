// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// cynsb_normals: area-weighted vertex normals of every (visual vertex, body) from the CSR
// vertex -> triangle adjacency. CPU reference: cynsb::EmbeddedVisualMesh::computeNormals.

import cynsb;

[[vk::binding(0, 0)]] StructuredBuffer<float4> gPositions;     // [body * vertexCount + v]
[[vk::binding(1, 0)]] StructuredBuffer<uint> gAdjOffsets;      // vertexCount + 1
[[vk::binding(2, 0)]] StructuredBuffer<uint> gAdjTriangles;    // incident triangle ids
[[vk::binding(3, 0)]] StructuredBuffer<uint> gTriangles;       // 3 vertex ids per triangle
[[vk::binding(4, 0)]] RWStructuredBuffer<float4> gNormals;     // [body * vertexCount + v]

[[vk::push_constant]] ConstantBuffer<CynsbNormalsPC> pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    const uint v = tid.x;
    const uint body = tid.y;
    if (v >= pc.vertexCount || body >= pc.bodyCount) {
        return;
    }
    const uint base = body * pc.vertexCount;
    float3 n = float3(0.0, 0.0, 0.0);
    const uint end = gAdjOffsets[v + 1u];
    for (uint a = gAdjOffsets[v]; a < end; ++a) {
        const uint t = gAdjTriangles[a];
        const float3 p0 = gPositions[base + gTriangles[t * 3u + 0u]].xyz;
        const float3 p1 = gPositions[base + gTriangles[t * 3u + 1u]].xyz;
        const float3 p2 = gPositions[base + gTriangles[t * 3u + 2u]].xyz;
        n += cross(p1 - p0, p2 - p0);
    }
    const float len = length(n);
    gNormals[base + v] = len > 1e-20 ? float4(n / len, 0.0) : float4(0.0, 1.0, 0.0, 0.0);
}
