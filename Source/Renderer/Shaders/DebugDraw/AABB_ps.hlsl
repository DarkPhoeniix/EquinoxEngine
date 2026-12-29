
#include "../UnifiedRootSignature.hlsli"

struct PixelInput
{
    float4 Position : SV_POSITION;
};

struct PassConstants
{
    float3 BoxMin;
    float _Padding0; // Vulkan push constants aren't padded to 16 bytes as in D3D12
    float3 BoxMax;
    float _Padding1;
    float4 Color;
};

URootConstants(PassConstants, PassCB);

float4 main(PixelInput input) : SV_Target
{
    return PassCB.Color;
}
