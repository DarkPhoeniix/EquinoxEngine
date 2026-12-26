#pragma once

#include "CommandSignature.h"

namespace rhi::vulkan
{
    // Vulkan has no command signature object: the kind of command and the distance between commands in the argument buffer
    // are passed when the indirect command is recorded, so this only stores them
    class VulkanCommandSignature : public CommandSignature
    {
    public:
        VulkanCommandSignature(const VulkanCommandSignature&) = delete;
        VulkanCommandSignature& operator=(const VulkanCommandSignature&) = delete;

        ~VulkanCommandSignature() override = default;

        std::uint32_t GetStride() const;

        void* GetNative() const override;

    private:
        friend class VulkanDevice;

        explicit VulkanCommandSignature(const std::vector<IndirectArgumentDescription>& arguments);

        std::uint32_t _stride;
    };
} // namespace rhi::vulkan
