#pragma once

#include "UILayer.h"

namespace rhi
{
    class DescriptorHeap;
} // namespace rhi

namespace ui
{
    class VulkanUILayer final : public UILayer
    {
    public:
        VulkanUILayer(rhi::Device* device, void* windowHandle);
        VulkanUILayer(const VulkanUILayer&) = delete;
        VulkanUILayer(VulkanUILayer&&) = default;
        ~VulkanUILayer() override;

        VulkanUILayer& operator=(const VulkanUILayer&) = delete;
        VulkanUILayer& operator=(VulkanUILayer&&) = default;

        void Begin() override;
        void End(rhi::CommandList* commandList) override;

        void OnWindowEvent(const core::WindowEvent& windowEvent) override;

    private:
        std::unique_ptr<rhi::DescriptorHeap> _descriptorHeap;

        rhi::Device* _device;
    };
} // namespace ui
