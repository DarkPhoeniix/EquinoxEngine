#pragma once

#include "CommandSignature.h"

namespace rhi::vulkan
{
    class VulkanDevice;

    // Layout of the commands in an ExecuteIndirect argument buffer. A lone dispatch maps to the core indirect dispatch, which only
    // needs the stride. Draws, and commands that also change bindings, are described by an indirect commands layout instead and
    // executed with VK_EXT_device_generated_commands
    class VulkanCommandSignature : public CommandSignature
    {
    public:
        VulkanCommandSignature(const VulkanCommandSignature&) = delete;
        VulkanCommandSignature& operator=(const VulkanCommandSignature&) = delete;

        ~VulkanCommandSignature() override;

        std::uint32_t GetStride() const;

        // Null for a lone dispatch
        vk::IndirectCommandsLayoutEXT GetIndirectCommandsLayout() const;

        void* GetNative() const override;

    private:
        friend class VulkanDevice;

        VulkanCommandSignature(VulkanDevice* device, const std::vector<IndirectArgumentDescription>& arguments, PipelineState* pipelineState, const std::string& name);

        void CreateIndirectCommandsLayout(const std::vector<IndirectArgumentDescription>& arguments, PipelineState* pipelineState, const std::string& name);

        std::uint32_t _stride;
        vk::IndirectCommandsLayoutEXT _layout;

        VulkanDevice* _device;
    };
} // namespace rhi::vulkan
