#include "RHI_PCH.h"

#include "VulkanCommandSignature.h"

namespace rhi::vulkan
{
    VulkanCommandSignature::VulkanCommandSignature(const std::vector<IndirectArgumentDescription>& arguments)
        : _stride(0)
    {
        // TODO: draws, and signatures that also change bindings, which need VK_EXT_device_generated_commands
        if (arguments.size() != 1 || arguments.front().Type != IndirectArgumentType::Dispatch)
        {
            NOT_IMPLEMENTED();
            return;
        }

        // Same layout as D3D12_DISPATCH_ARGUMENTS. The D3D12 backend aligns the stride to 16 bytes, and both read the same buffers
        _stride = Math::AlignUp(static_cast<std::uint32_t>(sizeof(vk::DispatchIndirectCommand)), 16);
    }

    std::uint32_t VulkanCommandSignature::GetStride() const
    {
        return _stride;
    }

    void* VulkanCommandSignature::GetNative() const
    {
        return nullptr;
    }
} // namespace rhi::vulkan
