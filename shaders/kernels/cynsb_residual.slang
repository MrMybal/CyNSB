// Copyright (c) 2026 CyNSB Contributors
// SPDX-License-Identifier: MIT
//
// cynsb_residual: residual decoder r = s_r * MLP(qhat, Xhat_i) on every (simulation vertex, body)
// - the points the decoder is trained on - with the CyNNL network evaluated inline
// (cynnlEvalInlineFp16: Composite Identity(qhat) + Frequency(Xhat) encoding, SiLU MLP, EMA
// weights). Anchored vertices get 0. cynsb_reconstruct interpolates the result on the visual mesh
// with the tet embedding, so the MLP cost is independent of the render resolution.
// CPU reference: SubspaceDecoder::addResidual.

import cynnl;
import cynsb;

[[vk::binding(0, 0)]] StructuredBuffer<CynnlInlineEvalDesc> gEvalDesc;
[[vk::binding(1, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gEncSlices;
[[vk::binding(2, 0)]] StructuredBuffer<CynnlGridLevelDesc> gGridLevels;
[[vk::binding(3, 0)]] ByteAddressBuffer gEncParamsFp16;
[[vk::binding(4, 0)]] StructuredBuffer<CynnlLayerDesc> gMlpLayers;
[[vk::binding(5, 0)]] ByteAddressBuffer gMlpFp16;
[[vk::binding(6, 0)]] StructuredBuffer<float> gLatent;          // per body: q[stride] then qhat[stride]
[[vk::binding(7, 0)]] StructuredBuffer<CynsbSimVertex> gSimVertices;
[[vk::binding(8, 0)]] RWStructuredBuffer<float4> gResidual;     // [body * simCount + i]

[[vk::push_constant]] ConstantBuffer<CynsbResidualPC> pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    const uint i = tid.x;
    const uint body = tid.y;
    if (i >= pc.simCount || body >= pc.bodyCount) {
        return;
    }
    const CynsbSimVertex sv = gSimVertices[i];
    float3 r = float3(0.0, 0.0, 0.0);
    if (sv.xhat.w != 0.0) {
        const uint qhatBase = body * pc.latentStride * 2u + pc.latentStride;
        float inVec[CYNNL_MAX_HIDDEN];
        for (uint k = 0u; k < CYNNL_MAX_HIDDEN; ++k) {
            inVec[k] = 0.0;
        }
        for (uint k = 0u; k < pc.latentDim; ++k) {
            inVec[k] = gLatent[qhatBase + k];
        }
        inVec[pc.latentDim + 0u] = sv.xhat.x;
        inVec[pc.latentDim + 1u] = sv.xhat.y;
        inVec[pc.latentDim + 2u] = sv.xhat.z;
        float outVec[CYNNL_MAX_HIDDEN];
        cynnlEvalInlineFp16(gEvalDesc[0], pc.networkId, gEncSlices, gGridLevels, gEncParamsFp16, gMlpLayers,
                            gMlpFp16, inVec, outVec);
        r = float3(outVec[0], outVec[1], outVec[2]) * pc.residualScale;
    }
    gResidual[body * pc.simCount + i] = float4(r, 0.0);
}
