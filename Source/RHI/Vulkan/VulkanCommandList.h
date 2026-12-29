#pragma once

#include "RHI/CommandList.h"

#include "VulkanHelpers.h"

namespace rhi::vulkan
{
    class VulkanCommandSignature;

    class VulkanCommandList final : public rhi::CommandList
    {
    public:
        VulkanCommandList(const VulkanCommandList&) = delete;
        VulkanCommandList(VulkanCommandList&& other) noexcept;
        ~VulkanCommandList() override;

        VulkanCommandList& operator=(const VulkanCommandList&) = delete;
        VulkanCommandList& operator=(VulkanCommandList&& other) noexcept;

        rhi::CommandListType GetCommandListType() const override;

        void SetPredication(std::shared_ptr<Buffer> buffer, std::uint64_t offset, PredicationOperation operation) override;

        void BeginQuery(QueryHeap* queryHeap, QueryType type, std::uint32_t index) override;
        void EndQuery(QueryHeap* queryHeap, QueryType type, std::uint32_t index) override;
        void ResolveQueryData(QueryHeap* queryHeap, QueryType type, std::uint32_t index, std::shared_ptr<Buffer> destination, std::uint64_t offset) override;
        void ResolveQueryData(QueryHeap* queryHeap, QueryType type, std::uint32_t index, std::uint32_t numQueries, std::shared_ptr<Buffer> destination, std::uint64_t offset) override;

        void TransitionBarriers(const std::vector<BufferBarrier>& barriers) override;
        void TransitionBarriers(const std::vector<TextureBarrier>& barriers) override;
        void UAVBarrier(std::shared_ptr<Buffer> buffer) override;
        void UAVBarrier(std::shared_ptr<Texture> texture) override;

        void CopyBuffer(std::shared_ptr<Buffer> sourceResource, std::shared_ptr<Buffer> destinationResource) override;
        void CopyBufferRegion(std::shared_ptr<Buffer> sourceResource, std::shared_ptr<Buffer> destinationResource, uint32_t numBytes, uint32_t sourceOffset, uint32_t destinationOffset) override;
        void CopyTexture(std::shared_ptr<Texture> sourceResource, std::shared_ptr<Texture> destinationResource) override;
        void CopyTextureRegion(std::shared_ptr<Texture> sourceResource, std::shared_ptr<Texture> destinationResource, uint32_t numBytes, uint32_t sourceOffset, uint32_t destinationOffset) override;
        void CopyBufferToTexture(std::shared_ptr<Buffer> intermediateBuffer, std::shared_ptr<Texture> destinationTexture, const std::vector<SubresourceData>& subresources) override;
        void CopyDataToBuffer(std::shared_ptr<Buffer> intermediateBuffer, std::shared_ptr<Buffer> destinationBuffer, const void* data, std::uint32_t numBytes) override;

        void SetGraphicsPipelineState(rhi::PipelineState* pipelineState) override;
        void SetComputePipelineState(rhi::PipelineState* pipelineState) override;
        void SetPrimitiveTopology(rhi::PrimitiveTopology primitiveTopology) override;
        void SetVertexBuffer(std::uint32_t slot, const rhi::VertexBufferView& vertexBufferView) override;
        void SetIndexBuffer(const rhi::IndexBufferView& indexBufferView) override;

        void SetRenderTarget(rhi::CPUDescriptor* renderTargetDescriptor, rhi::CPUDescriptor* depthStencilDescriptor) override;
        void SetRenderTargets(const std::vector<rhi::CPUDescriptor>& renderTargetDescriptors, rhi::CPUDescriptor* depthStencilDescriptor) override;
        void SetViewport(const Viewport& viewport, const ScissorRect& scissorRectangle) override;

        void ClearRTV(rhi::CPUDescriptor renderTargetView, const float color[4], ScissorRect* rectangle) override;
        void ClearDSV(rhi::CPUDescriptor depthStencilView, rhi::ClearFlags clearFlags, float depth, std::uint8_t stencil, ScissorRect* rectangle) override;

        void Draw(std::uint32_t vertexCount, std::uint32_t instanceCount, std::uint32_t startVertex, std::uint32_t startInstance) override;
        void DrawIndexed(std::uint32_t indexCount, std::uint32_t instanceCount, std::uint32_t startIndex, std::uint32_t baseVertex, std::uint32_t startInstance) override;
        void Dispatch(std::uint32_t xThreadGroupsCount, std::uint32_t yThreadGroupsCount, std::uint32_t zThreadGroupsCount) override;
        void ExecuteIndirect(rhi::CommandSignature* commandSignature, std::uint32_t maxCommandCount, std::shared_ptr<Buffer> argumentBuffer, std::shared_ptr<Buffer> countBuffer, std::uint32_t argumentBufferOffset, std::uint32_t countBufferOffset) override;

        void SetDescriptorHeaps(rhi::DescriptorHeap* descriptorHeap) override;
        void SetDescriptorHeaps(const std::vector<rhi::DescriptorHeap*>& descriptorHeaps) override;
        void SetGraphicsConstant(std::uint32_t index, std::uint32_t data, std::uint32_t offset) override;
        void SetComputeConstant(std::uint32_t index, std::uint32_t data, std::uint32_t offset) override;
        void SetGraphicsConstants(std::uint32_t index, std::uint32_t numValues, const void* data, std::uint32_t offset) override;
        void SetComputeConstants(std::uint32_t index, std::uint32_t numValues, const void* data, std::uint32_t offset) override;
        void SetGraphicsCBV(std::uint32_t index, rhi::Buffer* buffer, std::uint64_t offset) override;
        void SetComputeCBV(std::uint32_t index, rhi::Buffer* buffer, std::uint64_t offset) override;
        void SetGraphicsSRV(std::uint32_t index, std::uint64_t bufferLocation) override;
        void SetComputeSRV(std::uint32_t index, std::uint64_t bufferLocation) override;
        void SetGraphicsUAV(std::uint32_t index, std::uint64_t bufferLocation) override;
        void SetComputeUAV(std::uint32_t index, std::uint64_t bufferLocation) override;
        void SetGraphicsDescriptorTable(std::uint32_t index, rhi::GPUDescriptor descriptor) override;
        void SetComputeDescriptorTable(std::uint32_t index, rhi::GPUDescriptor descriptor) override;

        void Reset(rhi::PipelineState* pipelineState) override;
        void Close() override;

        void BeginEvent(const char* name, std::uint8_t color) override;
        void EndEvent() override;
        void SetMarker(const char* name, std::uint8_t color) override;

        void SetName(const std::string& name) override;

        void* GetNative() const override;

        // Begins a rendering instance on the attachments recorded by SetRenderTargets, if one isn't active.
        // Draws call it themselves; it is public for code that records draws straight into the command
        // buffer, like the ImGui backend
        void BeginRendering();

        // True once a swap chain image was transitioned in this list; only such lists synchronize with the presentation engine
        [[nodiscard]] bool UsesSwapChainImage() const { return _usesSwapChainImage; }

    private:
        friend class VulkanDevice;

        VulkanCommandList(rhi::Device* device, rhi::CommandListType type, const std::string& name = "");

        // Ends the active rendering instance. Every command that isn't allowed inside one (barriers,
        // copies, dispatches, clears, query resets) must call it first
        void EndRendering();

        // Binds the recorded bindless heap to set 1. It is bound again after each pipeline change, as every pipeline owns
        // its layout and other users of the command buffer (ImGui) disturb the sets with layouts of their own
        void BindDescriptorHeap(vk::PipelineBindPoint bindPoint, vk::PipelineLayout layout);

        // Binds the device's static samplers, after each pipeline change like the heap
        void BindStaticSamplers(vk::PipelineBindPoint bindPoint, vk::PipelineLayout layout);

        // Pushes a root CBV into the b0 binding of set 0, using the layout of the pipeline bound at bindPoint
        void PushCBV(vk::PipelineBindPoint bindPoint, vk::PipelineLayout layout, std::uint32_t index, rhi::Buffer* buffer, std::uint64_t offset);
        // Pushes root constants into the layout's push constant range; offset and numValues count 32-bit values
        void PushConstants(vk::PipelineLayout layout, std::uint32_t index, std::uint32_t numValues, const void* data, std::uint32_t offset);

        // Indirect draws that VK_EXT_device_generated_commands turns into GPU commands. It needs scratch memory for them
        void ExecuteGeneratedCommands(const VulkanCommandSignature& signature, std::uint32_t maxCommandCount, Buffer& argumentBuffer, Buffer* countBuffer, std::uint32_t argumentBufferOffset, std::uint32_t countBufferOffset);
        vk::DeviceAddress AcquirePreprocessBuffer(const vk::MemoryRequirements& requirements);
        void DestroyPreprocessBuffers();

        struct PreprocessBuffer
        {
            vk::Buffer Handle;
            VmaAllocation Allocation;
            vk::DeviceSize Size;
        };

        vk::CommandPool   _commandPool;
        vk::CommandBuffer _commandBuffer;
        CommandListType   _type;

        // Recorded by SetDescriptorHeaps and bound once a pipeline provides a layout
        rhi::DescriptorHeap* _boundDescriptorHeap;

        // Recorded by SetGraphicsPipelineState/SetComputePipelineState; descriptors are pushed with these layouts
        vk::PipelineLayout _graphicsPipelineLayout;
        vk::PipelineLayout _computePipelineLayout;
        vk::Pipeline _graphicsPipeline;

        // Recorded by SetRenderTargets; a null depth image view means no depth attachment
        std::vector<vk::RenderingAttachmentInfo> _colorAttachments;
        vk::RenderingAttachmentInfo _depthAttachment;
        vk::Rect2D _renderArea;
        std::uint32_t _layerCount;
        bool _isRendering;
        bool _usesSwapChainImage;

        // Reused after a reset, when the GPU is done with them; the first _usedPreprocessBuffers are taken
        std::vector<PreprocessBuffer> _preprocessBuffers;
        std::uint32_t _usedPreprocessBuffers;

        rhi::Device* _device;
    };
} // namespace rhi::vulkan
