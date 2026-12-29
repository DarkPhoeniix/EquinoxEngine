
#include "RHI_PCH.h"

#include "VulkanCommandList.h"

#include "VulkanBuffer.h"
#include "VulkanCommandQueue.h"
#include "VulkanCommandSignature.h"
#include "VulkanDescriptorHeap.h"
#include "VulkanDevice.h"
#include "VulkanHelpers.h"
#include "VulkanSwapChain.h"
#include "VulkanPipelineState.h"
#include "VulkanTexture.h"

#include "Buffer.h"
#include "QueryHeap.h"
#include "ResourceBarrier.h"
#include "StatisticsQuery.h"
#include "Texture.h"

#include <vma/vk_mem_alloc.h>
#include <vulkan/vulkan_format_traits.hpp>

#include <numeric>

namespace rhi::vulkan
{
    namespace
    {
        VulkanCommandQueue* SelectQueue(VulkanDevice* device, CommandListType type)
        {
            rhi::CommandQueue* queue = nullptr;
            switch (type)
            {
            case CommandListType::Graphics: queue = device->GetGraphicsQueue(); break;
            case CommandListType::Compute:  queue = device->GetComputeQueue();  break;
            case CommandListType::Copy:     queue = device->GetCopyQueue();     break;
            default:
                UNREACHABLE("Unsupported command list type!");
                queue = device->GetGraphicsQueue();
                break;
            }

            return static_cast<VulkanCommandQueue*>(queue);
        }

        vk::Rect2D GetRenderArea(const ScissorRect* rectangle, vk::Extent2D attachmentExtent)
        {
            vk::Rect2D renderArea = { .offset = { 0, 0 }, .extent = attachmentExtent };

            if (rectangle)
            {
                // D3D12 clamps rectangles to the render target; in Vulkan a render area outside of it is invalid
                const std::int64_t maxX = attachmentExtent.width;
                const std::int64_t maxY = attachmentExtent.height;
                const std::int64_t left   = std::clamp<std::int64_t>(rectangle->Left, 0, maxX);
                const std::int64_t top    = std::clamp<std::int64_t>(rectangle->Top, 0, maxY);
                const std::int64_t right  = std::clamp<std::int64_t>(rectangle->Right, left, maxX);
                const std::int64_t bottom = std::clamp<std::int64_t>(rectangle->Bottom, top, maxY);

                renderArea.offset = { static_cast<std::int32_t>(left), static_cast<std::int32_t>(top) };
                renderArea.extent = { static_cast<std::uint32_t>(right - left), static_cast<std::uint32_t>(bottom - top) };
            }

            return renderArea;
        }

        // The layout a texture has in the given state. It has to agree with the layout its descriptors are written with
        vk::ImageLayout GetTextureLayout(const Texture& texture, ResourceState state, bool isSwapChainImage)
        {
            const vk::ImageLayout layout = GetVkResourceStateInfo(state, isSwapChainImage).Layout;
            if (isSwapChainImage)
            {
                return layout;
            }

            // D3D12 implicitly promotes Common to a shader resource, so Common textures stay in the layout their SRV expects
            const bool isShaderResource = (texture.GetDescription().Flags & ResourceFlags::DenyShaderResource) != ResourceFlags::DenyShaderResource;
            if ((state == ResourceState::Common && isShaderResource) || layout == vk::ImageLayout::eShaderReadOnlyOptimal)
            {
                return GetVkDescriptorImageLayout(ResourceViewType::SRV, texture.GetFormat());
            }

            return layout;
        }

        struct AttachmentView
        {
            vk::ImageView View;
            vk::Extent2D Extent;
            std::uint32_t LayerCount;
        };

        AttachmentView GetAttachmentView(const CPUDescriptor& descriptor)
        {
            auto* heap = static_cast<VulkanDescriptorHeap*>(descriptor.Heap);
            ASSERT(heap, "Attachment descriptor was not issued by a heap.");

            const std::uint32_t slot = static_cast<std::uint32_t>(descriptor.ptr);

            const vk::ImageView imageView = heap->GetImageView(slot);
            ASSERT(imageView, "No attachment view has been created for this descriptor.");

            return { .View = imageView, .Extent = heap->GetImageViewExtent(slot), .LayerCount = heap->GetImageViewLayerCount(slot) };
        }
    } // namespace unnamed

    VulkanCommandList::VulkanCommandList(rhi::Device* device, rhi::CommandListType type, const std::string& name)
        : _commandPool(nullptr)
        , _commandBuffer(nullptr)
        , _type(type)
        , _boundDescriptorHeap(nullptr)
        , _graphicsPipelineLayout(nullptr)
        , _computePipelineLayout(nullptr)
        , _graphicsPipeline(nullptr)
        , _depthAttachment()
        , _renderArea()
        , _layerCount(1)
        , _isRendering(false)
        , _usesSwapChainImage(false)
        , _usedPreprocessBuffers(0)
        , _device(device)
    {
        vk::Device vkDevice = VulkanCast<vk::Device>(device->GetNative());

        const std::uint32_t queueFamily = SelectQueue(static_cast<VulkanDevice*>(device), type)->GetQueueFamilyIndex();

        const vk::CommandPoolCreateInfo poolInfo =
        {
            .flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
            .queueFamilyIndex = queueFamily
        };
        auto [poolResult, pool] = vkDevice.createCommandPool(poolInfo);
        VK_CHECK(poolResult, "Failed to create command pool for command list");
        _commandPool = pool;

        const vk::CommandBufferAllocateInfo allocInfo =
        {
            .commandPool = _commandPool,
            .level = vk::CommandBufferLevel::ePrimary,
            .commandBufferCount = 1
        };
        auto [allocResult, buffers] = vkDevice.allocateCommandBuffers(allocInfo);
        VK_CHECK(allocResult, "Failed to allocate command buffer");
        _commandBuffer = buffers[0];

        SetVulkanName(vkDevice, _commandBuffer, name);
    }

    VulkanCommandList::VulkanCommandList(VulkanCommandList&& other) noexcept
        : _commandPool(std::exchange(other._commandPool, nullptr))
        , _commandBuffer(std::exchange(other._commandBuffer, nullptr))
        , _type(other._type)
        , _boundDescriptorHeap(std::exchange(other._boundDescriptorHeap, nullptr))
        , _graphicsPipelineLayout(std::exchange(other._graphicsPipelineLayout, nullptr))
        , _computePipelineLayout(std::exchange(other._computePipelineLayout, nullptr))
        , _graphicsPipeline(std::exchange(other._graphicsPipeline, nullptr))
        , _colorAttachments(std::move(other._colorAttachments))
        , _depthAttachment(other._depthAttachment)
        , _renderArea(other._renderArea)
        , _layerCount(other._layerCount)
        , _isRendering(std::exchange(other._isRendering, false))
        , _usesSwapChainImage(std::exchange(other._usesSwapChainImage, false))
        , _preprocessBuffers(std::exchange(other._preprocessBuffers, {}))
        , _usedPreprocessBuffers(std::exchange(other._usedPreprocessBuffers, 0))
        , _device(other._device)
    {
    }

    VulkanCommandList::~VulkanCommandList()
    {
        vk::Device vkDevice = VulkanCast<vk::Device>(_device->GetNative());

        DestroyPreprocessBuffers();

        if (_commandBuffer)
        {
            vkDevice.freeCommandBuffers(_commandPool, _commandBuffer);
        }
        if (_commandPool)
        {
            vkDevice.destroyCommandPool(_commandPool);
        }
    }

    VulkanCommandList& VulkanCommandList::operator=(VulkanCommandList&& other) noexcept
    {
        if (this != &other)
        {
            _commandPool      = std::exchange(other._commandPool, nullptr);
            _commandBuffer    = std::exchange(other._commandBuffer, nullptr);
            _type             = other._type;
            _boundDescriptorHeap = std::exchange(other._boundDescriptorHeap, nullptr);
            _graphicsPipelineLayout = std::exchange(other._graphicsPipelineLayout, nullptr);
            _computePipelineLayout  = std::exchange(other._computePipelineLayout, nullptr);
            _graphicsPipeline = std::exchange(other._graphicsPipeline, nullptr);
            _colorAttachments = std::move(other._colorAttachments);
            _depthAttachment  = other._depthAttachment;
            _renderArea       = other._renderArea;
            _layerCount       = other._layerCount;
            _isRendering      = std::exchange(other._isRendering, false);
            _usesSwapChainImage = std::exchange(other._usesSwapChainImage, false);
            _preprocessBuffers = std::exchange(other._preprocessBuffers, {});
            _usedPreprocessBuffers = std::exchange(other._usedPreprocessBuffers, 0);
            _device           = other._device;
        }

        return *this;
    }

    rhi::CommandListType VulkanCommandList::GetCommandListType() const
    {
        return _type;
    }

    void VulkanCommandList::Reset(rhi::PipelineState*)
    {
        const vk::Result resetResult = _commandBuffer.reset();
        VK_CHECK(resetResult, "Failed to reset command buffer");

        constexpr vk::CommandBufferBeginInfo beginInfo =
        {
            .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit
        };
        const vk::Result beginResult = _commandBuffer.begin(beginInfo);
        VK_CHECK(beginResult, "Failed to begin command buffer");

        // The work of separate ExecuteCommandLists calls never overlaps in D3D12, so the render graph adds no barrier between
        // passes that use a resource in the same state, e.g. two compute passes writing one UAV. Vulkan orders nothing across
        // submissions on its own, so every command list waits for the writes of everything submitted before it
        const vk::MemoryBarrier2 submissionBarrier =
        {
            .srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
            .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
            .dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
            .dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite
        };
        _commandBuffer.pipelineBarrier2({ .memoryBarrierCount = 1, .pMemoryBarriers = &submissionBarrier });

        _boundDescriptorHeap = nullptr;
        _graphicsPipelineLayout = nullptr;
        _computePipelineLayout = nullptr;
        _graphicsPipeline = nullptr;
        _usedPreprocessBuffers = 0;
        _colorAttachments.clear();
        _depthAttachment = vk::RenderingAttachmentInfo{};
        _renderArea = vk::Rect2D{};
        _layerCount = 1;
        _isRendering = false;
        _usesSwapChainImage = false;
    }

    void VulkanCommandList::Close()
    {
        EndRendering();

        const vk::Result endResult = _commandBuffer.end();
        VK_CHECK(endResult, "Failed to end command buffer");
    }

    void* VulkanCommandList::GetNative() const
    {
        return VulkanNative(_commandBuffer);
    }

    void VulkanCommandList::SetPredication(std::shared_ptr<Buffer>, std::uint64_t, PredicationOperation) { NOT_IMPLEMENTED(); }

    void VulkanCommandList::BeginQuery(QueryHeap* queryHeap, QueryType type, std::uint32_t index)
    {
        EndRendering();

        vk::QueryPool queryPool = VulkanCast<vk::QueryPool>(queryHeap->GetNative());

        _commandBuffer.resetQueryPool(queryPool, index, 1);

        if (type != QueryType::Timestamp)
        {
            _commandBuffer.beginQuery(queryPool, index, {});
        }
    }

    void VulkanCommandList::EndQuery(QueryHeap* queryHeap, QueryType type, std::uint32_t index)
    {
        EndRendering();

        vk::QueryPool queryPool = VulkanCast<vk::QueryPool>(queryHeap->GetNative());

        if (type == QueryType::Timestamp)
        {
            _commandBuffer.resetQueryPool(queryPool, index, 1);
            _commandBuffer.writeTimestamp2(vk::PipelineStageFlagBits2::eBottomOfPipe, queryPool, index);
        }
        else
        {
            _commandBuffer.endQuery(queryPool, index);
        }
    }

    void VulkanCommandList::ResolveQueryData(QueryHeap* queryHeap, QueryType type, std::uint32_t index, std::shared_ptr<Buffer> destination, std::uint64_t offset)
    {
        ResolveQueryData(queryHeap, type, index, 1, destination, offset);
    }

    void VulkanCommandList::ResolveQueryData(QueryHeap* queryHeap, QueryType type, std::uint32_t index, std::uint32_t numQueries, std::shared_ptr<Buffer> destination, std::uint64_t offset)
    {
        EndRendering();

        constexpr std::uint64_t statisticsCount = sizeof(PipelineStatistics) / sizeof(std::uint64_t);
        const vk::DeviceSize stride = (type == QueryType::PipelineStatistics)
            ? (sizeof(std::uint64_t) * statisticsCount)
            : sizeof(std::uint64_t);

        _commandBuffer.copyQueryPoolResults(VulkanCast<vk::QueryPool>(queryHeap->GetNative()),
            index,
            numQueries,
            VulkanCast<vk::Buffer>(destination->GetNative()),
            offset,
            stride,
            vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait);
    }

    void VulkanCommandList::TransitionBarriers(const std::vector<BufferBarrier>& barriers)
    {
		if (barriers.empty())
		{
			return;
		}

        EndRendering();

		std::vector<vk::BufferMemoryBarrier2> bufferBarriers;

        for (const auto& barrier : barriers)
        {
            std::shared_ptr<Buffer> buffer = barrier.TargetResource.lock();
            if (!buffer)
            {
                LOG_WARNING("Skipping barrier for an expired buffer.");
                continue;
            }

            auto* vulkanBuffer = static_cast<VulkanBuffer*>(buffer.get());
            const bool isZeroed = std::exchange(vulkanBuffer->_needsZeroing, false);
            if (isZeroed)
            {
                _commandBuffer.fillBuffer(vulkanBuffer->_buffer, 0, vk::WholeSize, 0);
            }

			const ResourceStateInfo before = GetVkResourceStateInfo(isZeroed ? ResourceState::CopyDest : barrier.BeforeState, false);
			const ResourceStateInfo after = GetVkResourceStateInfo(barrier.AfterState, false);

			bufferBarriers.push_back(
				{
					.srcStageMask = before.Stage,
					.srcAccessMask = before.Access,
					.dstStageMask = after.Stage,
					.dstAccessMask = after.Access,
					.buffer = VulkanCast<vk::Buffer>(buffer->GetNative()),
					.offset = 0,
					.size = vk::WholeSize
				});

			buffer->SetCurrentState(barrier.AfterState);
        }

        const vk::DependencyInfo dependencyInfo =
        {
            .bufferMemoryBarrierCount = static_cast<std::uint32_t>(bufferBarriers.size()),
            .pBufferMemoryBarriers = bufferBarriers.data()
        };

        _commandBuffer.pipelineBarrier2(dependencyInfo);
    }

    void VulkanCommandList::TransitionBarriers(const std::vector<TextureBarrier>& barriers)
    {
		if (barriers.empty())
		{
			return;
		}

        EndRendering();

        auto* swapChain = static_cast<VulkanSwapChain*>(static_cast<VulkanDevice*>(_device)->GetSwapChain());

        std::vector<vk::ImageMemoryBarrier2> imageBarriers;
        imageBarriers.reserve(barriers.size());

        for (const TextureBarrier& barrier : barriers)
        {
            std::shared_ptr<Texture> texture = barrier.TargetResource.lock();
            if (!texture)
            {
                LOG_WARNING("Skipping barrier for an expired texture.");
                continue;
            }

            auto* vulkanTexture = static_cast<VulkanTexture*>(texture.get());
            const bool isSwapChainImage = swapChain && swapChain->OwnsTexture(texture.get());
            _usesSwapChainImage |= isSwapChainImage;

            const ResourceStateInfo before = GetVkResourceStateInfo(barrier.BeforeState, isSwapChainImage);
            const ResourceStateInfo after = GetVkResourceStateInfo(barrier.AfterState, isSwapChainImage);

            // An undefined old layout discards the contents, so it is only right for the first use of a texture and for an
            // acquired swap chain image, which is always overwritten
            const bool discardContents = isSwapChainImage
                ? (barrier.BeforeState == ResourceState::Present)
                : !vulkanTexture->_isLayoutDefined;
            const vk::ImageLayout oldLayout = discardContents
                ? vk::ImageLayout::eUndefined
                : GetTextureLayout(*texture, barrier.BeforeState, isSwapChainImage);

            imageBarriers.push_back(
            {
                .srcStageMask = before.Stage,
                .srcAccessMask = before.Access,
                .dstStageMask = after.Stage,
                .dstAccessMask = after.Access,
                .oldLayout = oldLayout,
                .newLayout = GetTextureLayout(*texture, barrier.AfterState, isSwapChainImage),
                .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
                .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
                .image = VulkanCast<vk::Image>(texture->GetNative()),
                .subresourceRange =
                {
                    .aspectMask = GetVkImageAspect(texture->GetFormat()),
                    .baseMipLevel = 0,
                    .levelCount = vk::RemainingMipLevels,
                    .baseArrayLayer = 0,
                    .layerCount = vk::RemainingArrayLayers
                }
            });

            vulkanTexture->_isLayoutDefined = true;
            texture->SetCurrentState(barrier.AfterState);
        }

        const vk::DependencyInfo dependencyInfo =
        {
            .imageMemoryBarrierCount = static_cast<std::uint32_t>(imageBarriers.size()),
            .pImageMemoryBarriers = imageBarriers.data()
        };

        _commandBuffer.pipelineBarrier2(dependencyInfo);
    }

    void VulkanCommandList::UAVBarrier(std::shared_ptr<Buffer> buffer)
    {
        EndRendering();

        const vk::MemoryBarrier2 barrier =
        {
            .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
            .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eAllCommands,
            .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite
        };

        const vk::DependencyInfo dependencyInfo =
        {
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &barrier
        };

        _commandBuffer.pipelineBarrier2(dependencyInfo);
    }

    void VulkanCommandList::UAVBarrier(std::shared_ptr<Texture> texture)
    {
        EndRendering();

        const vk::MemoryBarrier2 barrier =
        {
            .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
            .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eAllCommands,
            .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite
        };

        const vk::DependencyInfo dependencyInfo =
        {
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &barrier
        };

        _commandBuffer.pipelineBarrier2(dependencyInfo);
    }

    void VulkanCommandList::CopyBuffer(std::shared_ptr<Buffer> sourceResource, std::shared_ptr<Buffer> destinationResource)
    {
        EndRendering();

        static_cast<VulkanBuffer*>(destinationResource.get())->_needsZeroing = false;

        const vk::BufferCopy region =
        {
            .srcOffset = 0,
            .dstOffset = 0,
            .size = std::min<vk::DeviceSize>(sourceResource->GetSize(), destinationResource->GetSize())
        };

        _commandBuffer.copyBuffer(VulkanCast<vk::Buffer>(sourceResource->GetNative()),
                                  VulkanCast<vk::Buffer>(destinationResource->GetNative()),
                                  region);
    }

    void VulkanCommandList::CopyBufferRegion(std::shared_ptr<Buffer> sourceResource, std::shared_ptr<Buffer> destinationResource, uint32_t numBytes, uint32_t sourceOffset, uint32_t destinationOffset)
    {
        EndRendering();

        const vk::BufferCopy region = { .srcOffset = sourceOffset, .dstOffset = destinationOffset, .size = numBytes };

        _commandBuffer.copyBuffer(VulkanCast<vk::Buffer>(sourceResource->GetNative()),
                                  VulkanCast<vk::Buffer>(destinationResource->GetNative()),
                                  region);
    }

    void VulkanCommandList::CopyTextureRegion(std::shared_ptr<Texture>, std::shared_ptr<Texture>, uint32_t, uint32_t, uint32_t)                       { NOT_IMPLEMENTED(); }

    void VulkanCommandList::CopyTexture(std::shared_ptr<Texture> sourceResource, std::shared_ptr<Texture> destinationResource)
    {
        EndRendering();

        const TextureDescription& source = sourceResource->GetDescription();
        const TextureDescription& destination = destinationResource->GetDescription();

        ASSERT(source.Format == destination.Format, "CopyTexture copies raw texels; both textures must have the same format.");
        ASSERT(source.Width == destination.Width && source.Height == destination.Height &&
               source.DepthOrArraySize == destination.DepthOrArraySize && source.MipLevels == destination.MipLevels,
               "CopyTexture copies the whole resource; both textures must have the same size, array size and mip count.");

        const bool is3D = source.Dimension == TextureDimension::Texture3D;
        const vk::ImageAspectFlags aspect = GetVkImageAspect(source.Format);

        std::vector<vk::ImageCopy> regions(source.MipLevels);
        for (std::uint32_t mipLevel = 0; mipLevel < source.MipLevels; ++mipLevel)
        {
            const vk::ImageSubresourceLayers subresource =
            {
                .aspectMask = aspect,
                .mipLevel = mipLevel,
                .baseArrayLayer = 0,
                .layerCount = is3D ? 1u : source.DepthOrArraySize
            };

            regions[mipLevel] =
            {
                .srcSubresource = subresource,
                .srcOffset = { 0, 0, 0 },
                .dstSubresource = subresource,
                .dstOffset = { 0, 0, 0 },
                .extent =
                {
                    .width = std::max(source.Width >> mipLevel, 1u),
                    .height = std::max(source.Height >> mipLevel, 1u),
                    .depth = is3D ? std::max(static_cast<std::uint32_t>(source.DepthOrArraySize) >> mipLevel, 1u) : 1u
                }
            };
        }

        _commandBuffer.copyImage(VulkanCast<vk::Image>(sourceResource->GetNative()), vk::ImageLayout::eTransferSrcOptimal,
                                 VulkanCast<vk::Image>(destinationResource->GetNative()), vk::ImageLayout::eTransferDstOptimal,
                                 regions);
    }

    void VulkanCommandList::CopyBufferToTexture(std::shared_ptr<Buffer> intermediateBuffer,
                                                std::shared_ptr<Texture> destinationTexture,
                                                const std::vector<SubresourceData>& subresources)
    {
        EndRendering();

        const TextureDescription& description = destinationTexture->GetDescription();
        const vk::Format format = GetVkFormat(description.Format);
        const std::uint32_t blockSize = vk::blockSize(format);
        const std::array<std::uint8_t, 3> blockExtent = vk::blockExtent(format);
        const bool is3D = description.Dimension == TextureDimension::Texture3D;

        const std::uint64_t offsetAlignment = std::lcm<std::uint64_t>(blockSize, 4);

        const std::uint32_t subresourceCount = static_cast<std::uint32_t>(subresources.size());

        std::vector<vk::BufferImageCopy> regions(subresourceCount);
        std::vector<std::uint32_t> numRows(subresourceCount);
        std::vector<std::uint64_t> rowSizeInBytes(subresourceCount);

        std::uint64_t requiredSize = 0;
        for (std::uint32_t i = 0; i < subresourceCount; ++i)
        {
            const std::uint32_t mipLevel = i % description.MipLevels;
            const std::uint32_t arrayLayer = i / description.MipLevels;

            const vk::Extent3D extent =
            {
                .width = std::max(description.Width >> mipLevel, 1u),
                .height = std::max(description.Height >> mipLevel, 1u),
                .depth = is3D ? std::max(static_cast<std::uint32_t>(description.DepthOrArraySize) >> mipLevel, 1u) : 1u
            };

            numRows[i] = (extent.height + blockExtent[1] - 1) / blockExtent[1];
            rowSizeInBytes[i] = static_cast<std::uint64_t>((extent.width + blockExtent[0] - 1) / blockExtent[0]) * blockSize;

            const std::uint64_t offset = (requiredSize + offsetAlignment - 1) / offsetAlignment * offsetAlignment;

            regions[i] =
            {
                .bufferOffset = offset,
                .bufferRowLength = 0,
                .bufferImageHeight = 0,
                .imageSubresource =
                {
                    .aspectMask = GetVkImageAspect(description.Format),
                    .mipLevel = mipLevel,
                    .baseArrayLayer = arrayLayer,
                    .layerCount = 1
                },
                .imageOffset = { 0, 0, 0 },
                .imageExtent = extent
            };

            requiredSize = offset + rowSizeInBytes[i] * numRows[i] * extent.depth;
        }

        FAIL(intermediateBuffer->GetSize() >= requiredSize, "Intermediate buffer is too small for the upload.");

        std::uint8_t* mappedData = intermediateBuffer->Map<std::uint8_t>();

        for (std::uint32_t i = 0; i < subresourceCount; ++i)
        {
            const vk::BufferImageCopy& region = regions[i];
            const SubresourceData& src = subresources[i];
            const std::uint64_t slicePitch = rowSizeInBytes[i] * numRows[i];

            std::uint8_t* dstSlice = mappedData + region.bufferOffset;
            const std::uint8_t* srcSlice = static_cast<const std::uint8_t*>(src.Data);

            for (std::uint32_t depthSlice = 0; depthSlice < region.imageExtent.depth; ++depthSlice)
            {
                std::uint8_t* dstDepth       = dstSlice + slicePitch * depthSlice;
                const std::uint8_t* srcDepth = srcSlice + src.SlicePitch * depthSlice;

                for (std::uint32_t row = 0; row < numRows[i]; ++row)
                {
                    memcpy(dstDepth + rowSizeInBytes[i] * row,
                           srcDepth + src.RowPitch * row,
                           rowSizeInBytes[i]);
                }
            }
        }

        intermediateBuffer->Unmap();

        // Unlike a D3D12 resource created in CopyDest, a new image is always in the undefined layout
        if (!static_cast<VulkanTexture*>(destinationTexture.get())->_isLayoutDefined)
        {
            TransitionBarriers(std::vector<TextureBarrier>{ { destinationTexture, ResourceState::Common, ResourceState::CopyDest } });
        }

        _commandBuffer.copyBufferToImage(VulkanCast<vk::Buffer>(intermediateBuffer->GetNative()),
                                         VulkanCast<vk::Image>(destinationTexture->GetNative()),
                                         vk::ImageLayout::eTransferDstOptimal,
                                         regions);
    }

    void VulkanCommandList::CopyDataToBuffer(std::shared_ptr<Buffer> intermediateBuffer, std::shared_ptr<Buffer> destinationBuffer, const void* data, std::uint32_t numBytes)
    {
        EndRendering();

        FAIL(intermediateBuffer->GetSize() >= numBytes, "Intermediate buffer is too small for the upload.");

        static_cast<VulkanBuffer*>(destinationBuffer.get())->_needsZeroing = false;

        std::uint8_t* mappedData = intermediateBuffer->Map<std::uint8_t>();
        memcpy(mappedData, data, numBytes);
        intermediateBuffer->Unmap();

        const vk::BufferCopy region = { .srcOffset = 0, .dstOffset = 0, .size = numBytes };

        _commandBuffer.copyBuffer(VulkanCast<vk::Buffer>(intermediateBuffer->GetNative()),
                                  VulkanCast<vk::Buffer>(destinationBuffer->GetNative()),
                                  region);
    }

    void VulkanCommandList::SetGraphicsPipelineState(rhi::PipelineState* pipelineState)
    {
		_commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, VulkanCast<vk::Pipeline>(pipelineState->GetNative()));
        _graphicsPipeline = VulkanCast<vk::Pipeline>(pipelineState->GetNative());
        _graphicsPipelineLayout = static_cast<VulkanPipelineState*>(pipelineState)->GetPipelineLayout();
        BindStaticSamplers(vk::PipelineBindPoint::eGraphics, _graphicsPipelineLayout);
        BindDescriptorHeap(vk::PipelineBindPoint::eGraphics, _graphicsPipelineLayout);
    }

    void VulkanCommandList::SetComputePipelineState(rhi::PipelineState* pipelineState)
    {
		_commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, VulkanCast<vk::Pipeline>(pipelineState->GetNative()));
        _computePipelineLayout = static_cast<VulkanPipelineState*>(pipelineState)->GetPipelineLayout();
        BindStaticSamplers(vk::PipelineBindPoint::eCompute, _computePipelineLayout);
        BindDescriptorHeap(vk::PipelineBindPoint::eCompute, _computePipelineLayout);
    }

    void VulkanCommandList::SetPrimitiveTopology(rhi::PrimitiveTopology primitiveTopology)
    {
		_commandBuffer.setPrimitiveTopology(GetVkPrimitiveTopology(primitiveTopology));
    }

    void VulkanCommandList::SetVertexBuffer(std::uint32_t slot, const rhi::VertexBufferView& vertexBufferView)
    {
        ASSERT(vertexBufferView.Buffer, "Vertex buffer view has no buffer.");

        const vk::Buffer buffer     = VulkanCast<vk::Buffer>(vertexBufferView.Buffer->GetNative());
        const vk::DeviceSize offset = vertexBufferView.Offset;
        const vk::DeviceSize size   = vertexBufferView.SizeInBytes;
        const vk::DeviceSize stride = vertexBufferView.StrideInBytes;

        _commandBuffer.bindVertexBuffers2(slot, buffer, offset, size, stride);
    }

    void VulkanCommandList::SetIndexBuffer(const rhi::IndexBufferView& indexBufferView)
    {
        ASSERT(indexBufferView.Buffer, "Index buffer view has no buffer.");

        _commandBuffer.bindIndexBuffer(VulkanCast<vk::Buffer>(indexBufferView.Buffer->GetNative()),
                                       indexBufferView.Offset,
                                       GetVkIndexType(indexBufferView.Format));
    }

    void VulkanCommandList::SetRenderTarget(rhi::CPUDescriptor* renderTargetView, rhi::CPUDescriptor* depthStencilView)
    {
        if (renderTargetView)
        {
            SetRenderTargets({ *renderTargetView }, depthStencilView);
        }
        else
        {
            SetRenderTargets({}, depthStencilView);
        }
    }

    void VulkanCommandList::SetRenderTargets(const std::vector<rhi::CPUDescriptor>& renderTargetViews, rhi::CPUDescriptor* depthStencilView)
    {
        EndRendering();

        _colorAttachments.clear();
        _depthAttachment = vk::RenderingAttachmentInfo{};

        vk::Extent2D extent = { std::numeric_limits<std::uint32_t>::max(), std::numeric_limits<std::uint32_t>::max() };
        std::uint32_t layerCount = std::numeric_limits<std::uint32_t>::max();
        auto fitExtent = [&extent, &layerCount](const AttachmentView& attachment)
        {
            extent.width = std::min(extent.width, attachment.Extent.width);
            extent.height = std::min(extent.height, attachment.Extent.height);
            layerCount = std::min(layerCount, attachment.LayerCount);
        };

        _colorAttachments.reserve(renderTargetViews.size());
        for (const rhi::CPUDescriptor& renderTargetView : renderTargetViews)
        {
            const AttachmentView attachment = GetAttachmentView(renderTargetView);

            _colorAttachments.push_back(
            {
                .imageView = attachment.View,
                .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
                .loadOp = vk::AttachmentLoadOp::eLoad,
                .storeOp = vk::AttachmentStoreOp::eStore
            });

            fitExtent(attachment);
        }

        if (depthStencilView)
        {
            const AttachmentView attachment = GetAttachmentView(*depthStencilView);

            _depthAttachment =
            {
                .imageView = attachment.View,
                .imageLayout = vk::ImageLayout::eDepthStencilAttachmentOptimal,
                .loadOp = vk::AttachmentLoadOp::eLoad,
                .storeOp = vk::AttachmentStoreOp::eStore
            };

            fitExtent(attachment);
        }

        const bool hasAttachments = !_colorAttachments.empty() || _depthAttachment.imageView;
        _renderArea = hasAttachments
            ? vk::Rect2D{ .offset = { 0, 0 }, .extent = extent }
            : vk::Rect2D{};
        _layerCount = hasAttachments ? layerCount : 1;
    }

    void VulkanCommandList::BeginRendering()
    {
        if (_isRendering)
        {
            return;
        }

        ASSERT(!_colorAttachments.empty() || _depthAttachment.imageView, "Drawing without render targets; call SetRenderTargets first.");

        const vk::RenderingInfo renderingInfo =
        {
            .renderArea = _renderArea,
            .layerCount = _layerCount,
            .colorAttachmentCount = static_cast<std::uint32_t>(_colorAttachments.size()),
            .pColorAttachments = _colorAttachments.data(),
            .pDepthAttachment = _depthAttachment.imageView ? &_depthAttachment : nullptr
        };

        _commandBuffer.beginRendering(renderingInfo);
        _isRendering = true;
    }

    void VulkanCommandList::EndRendering()
    {
        if (_isRendering)
        {
            _commandBuffer.endRendering();
            _isRendering = false;
        }
    }

    void VulkanCommandList::SetViewport(const Viewport& viewport, const ScissorRect& scissorRect)
    {
        // A negative height flips the viewport, so clip space +Y points up and the winding order is the same as in D3D12
        const vk::Viewport vkViewport =
        {
            .x = viewport.TopLeftX,
            .y = viewport.TopLeftY + viewport.Height,
            .width = viewport.Width,
            .height = -viewport.Height,
            .minDepth = viewport.MinDepth,
            .maxDepth = viewport.MaxDepth
        };
        _commandBuffer.setViewport(0, vkViewport);

        // The scissor is dynamic state, so it has to be set before any draw. Offsets can't be negative
        const std::int32_t left   = std::max<std::int32_t>(scissorRect.Left, 0);
        const std::int32_t top    = std::max<std::int32_t>(scissorRect.Top, 0);
        const std::int32_t right  = std::max<std::int32_t>(scissorRect.Right, left);
        const std::int32_t bottom = std::max<std::int32_t>(scissorRect.Bottom, top);
        const vk::Rect2D scissor =
        {
            .offset = { left, top },
            .extent = { static_cast<std::uint32_t>(right - left), static_cast<std::uint32_t>(bottom - top) }
        };
        _commandBuffer.setScissor(0, scissor);
    }

    void VulkanCommandList::ClearRTV(rhi::CPUDescriptor renderTargetView, const float color[4], ScissorRect* rectangle)
    {
        EndRendering();

        auto* heap = static_cast<VulkanDescriptorHeap*>(renderTargetView.Heap);
        ASSERT(heap, "Render target descriptor was not issued by a heap.");

        const std::uint32_t slot = static_cast<std::uint32_t>(renderTargetView.ptr);

        vk::ImageView imageView = heap->GetImageView(slot);
        ASSERT(imageView, "No render target view has been created for this descriptor.");

        const vk::RenderingAttachmentInfo attachmentInfo =
        {
            .imageView = imageView,
            .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
            .loadOp = vk::AttachmentLoadOp::eClear,
            .storeOp = vk::AttachmentStoreOp::eStore,
            .clearValue = { .color = { std::array<float, 4>{ color[0], color[1], color[2], color[3] } } }
        };

        const vk::Rect2D renderArea = GetRenderArea(rectangle, heap->GetImageViewExtent(slot));

        const vk::RenderingInfo renderingInfo =
        {
            .renderArea = renderArea,
            .layerCount = heap->GetImageViewLayerCount(slot),
            .colorAttachmentCount = 1,
            .pColorAttachments = &attachmentInfo
        };

        _commandBuffer.beginRendering(renderingInfo);
        _commandBuffer.endRendering();
    }
    void VulkanCommandList::ClearDSV(rhi::CPUDescriptor depthStencilView, rhi::ClearFlags clearFlags, float depth, std::uint8_t stencil, ScissorRect* rectangle)
    {
        EndRendering();

        auto* heap = static_cast<VulkanDescriptorHeap*>(depthStencilView.Heap);
        ASSERT(heap, "Depth stencil descriptor was not issued by a heap.");

        const std::uint32_t slot = static_cast<std::uint32_t>(depthStencilView.ptr);

        vk::ImageView imageView = heap->GetImageView(slot);
        ASSERT(imageView, "No depth stencil view has been created for this descriptor.");

        const vk::RenderingAttachmentInfo attachmentInfo =
        {
            .imageView = imageView,
            .imageLayout = vk::ImageLayout::eDepthStencilAttachmentOptimal,
            .loadOp = vk::AttachmentLoadOp::eClear,
            .storeOp = vk::AttachmentStoreOp::eStore,
            .clearValue = { .depthStencil = { .depth = depth, .stencil = stencil } }
        };

        const bool clearDepth = (clearFlags == ClearFlags::Depth) || (clearFlags == ClearFlags::DepthStencil);
        const bool clearStencil = (clearFlags == ClearFlags::Stencil) || (clearFlags == ClearFlags::DepthStencil);

        const vk::Rect2D renderArea = GetRenderArea(rectangle, heap->GetImageViewExtent(slot));

        const vk::RenderingInfo renderingInfo =
        {
            .renderArea = renderArea,
            .layerCount = heap->GetImageViewLayerCount(slot),
            .pDepthAttachment = clearDepth ? &attachmentInfo : nullptr,
            .pStencilAttachment = clearStencil ? &attachmentInfo : nullptr
        };

        _commandBuffer.beginRendering(renderingInfo);
        _commandBuffer.endRendering();
    }

    void VulkanCommandList::Draw(std::uint32_t vertexCount, std::uint32_t instanceCount, std::uint32_t firstVertex, std::uint32_t firstInstance)
    {
        BeginRendering();
		_commandBuffer.draw(vertexCount, instanceCount, firstVertex, firstInstance);
    }
    void VulkanCommandList::DrawIndexed(std::uint32_t indexCount, std::uint32_t instanceCount, std::uint32_t startIndex, std::uint32_t baseVertex, std::uint32_t startInstance)
    {
        BeginRendering();
		_commandBuffer.drawIndexed(indexCount, instanceCount, startIndex, baseVertex, startInstance);
    }
    void VulkanCommandList::Dispatch(std::uint32_t xThreadGroupsCount, std::uint32_t yThreadGroupsCount, std::uint32_t zThreadGroupsCount)
    {
        EndRendering();
		_commandBuffer.dispatch(xThreadGroupsCount, yThreadGroupsCount, zThreadGroupsCount);
    }

    void VulkanCommandList::ExecuteIndirect(rhi::CommandSignature* commandSignature, std::uint32_t maxCommandCount, std::shared_ptr<Buffer> argumentBuffer, std::shared_ptr<Buffer> countBuffer, std::uint32_t argumentBufferOffset, std::uint32_t countBufferOffset)
    {
        const auto* signature = static_cast<VulkanCommandSignature*>(commandSignature);
        if (signature->GetIndirectCommandsLayout())
        {
            ExecuteGeneratedCommands(*signature, maxCommandCount, *argumentBuffer, countBuffer.get(), argumentBufferOffset, countBufferOffset);
            return;
        }

        if (countBuffer)
        {
            // TODO: Vulkan has no core indirect dispatch that reads the number of commands from a buffer
            NOT_IMPLEMENTED();
            return;
        }

        EndRendering();

        const vk::Buffer arguments = VulkanCast<vk::Buffer>(argumentBuffer->GetNative());
        const vk::DeviceSize stride = signature->GetStride();
        for (std::uint32_t i = 0; i < maxCommandCount; ++i)
        {
            _commandBuffer.dispatchIndirect(arguments, argumentBufferOffset + i * stride);
        }
    }

    void VulkanCommandList::ExecuteGeneratedCommands(const VulkanCommandSignature& signature, std::uint32_t maxCommandCount, Buffer& argumentBuffer, Buffer* countBuffer, std::uint32_t argumentBufferOffset, std::uint32_t countBufferOffset)
    {
        ASSERT(_graphicsPipeline, "Indirect draws need a graphics pipeline state to be set.");

        // D3D12 accepts zero commands, Vulkan doesn't
        if (maxCommandCount == 0)
        {
            return;
        }

        const vk::GeneratedCommandsPipelineInfoEXT pipelineInfo = { .pipeline = _graphicsPipeline };

        const vk::GeneratedCommandsMemoryRequirementsInfoEXT requirementsInfo =
        {
            .pNext = &pipelineInfo,
            .indirectCommandsLayout = signature.GetIndirectCommandsLayout(),
            .maxSequenceCount = maxCommandCount
        };
        const vk::MemoryRequirements requirements = VulkanCast<vk::Device>(_device->GetNative())
            .getGeneratedCommandsMemoryRequirementsEXT(requirementsInfo).memoryRequirements;

        const vk::GeneratedCommandsInfoEXT generatedCommandsInfo =
        {
            .pNext = &pipelineInfo,
            .shaderStages = vk::ShaderStageFlagBits::eAllGraphics,
            .indirectCommandsLayout = signature.GetIndirectCommandsLayout(),
            .indirectAddress = argumentBuffer.GetVirtualAddress(argumentBufferOffset),
            .indirectAddressSize = static_cast<vk::DeviceSize>(maxCommandCount) * signature.GetStride(),
            .preprocessAddress = (requirements.size > 0) ? AcquirePreprocessBuffer(requirements) : 0,
            .preprocessSize = requirements.size,
            .maxSequenceCount = maxCommandCount,
            .sequenceCountAddress = countBuffer ? countBuffer->GetVirtualAddress(countBufferOffset) : 0
        };

        BeginRendering();

        // As in D3D12, the bindings that the commands change have to be set again afterwards
        _commandBuffer.executeGeneratedCommandsEXT(vk::False, generatedCommandsInfo);
    }

    vk::DeviceAddress VulkanCommandList::AcquirePreprocessBuffer(const vk::MemoryRequirements& requirements)
    {
        const VmaAllocator allocator = static_cast<VulkanDevice*>(_device)->GetAllocator();

        if (_usedPreprocessBuffers == _preprocessBuffers.size())
        {
            _preprocessBuffers.emplace_back();
        }

        PreprocessBuffer& preprocessBuffer = _preprocessBuffers[_usedPreprocessBuffers++];
        if (preprocessBuffer.Size < requirements.size)
        {
            if (preprocessBuffer.Handle)
            {
                vmaDestroyBuffer(allocator, preprocessBuffer.Handle, preprocessBuffer.Allocation);
            }

            // The preprocess usage only exists in the extended flags, which replace the ones in the create info
            const vk::BufferUsageFlags2CreateInfo usageInfo =
            {
                .usage = vk::BufferUsageFlagBits2::ePreprocessBufferEXT | vk::BufferUsageFlagBits2::eShaderDeviceAddress
            };
            const vk::BufferCreateInfo createInfo =
            {
                .pNext = &usageInfo,
                .size = requirements.size,
                .usage = vk::BufferUsageFlagBits::eShaderDeviceAddress,
                .sharingMode = vk::SharingMode::eExclusive
            };

            VmaAllocationCreateInfo allocationInfo = {};
            allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            allocationInfo.memoryTypeBits = requirements.memoryTypeBits;

            VkBuffer buffer = VK_NULL_HANDLE;
            const VkResult result = vmaCreateBufferWithAlignment(allocator,
                reinterpret_cast<const VkBufferCreateInfo*>(&createInfo),
                &allocationInfo,
                requirements.alignment,
                &buffer,
                &preprocessBuffer.Allocation,
                nullptr);
            VK_CHECK(static_cast<vk::Result>(result), "Failed to allocate a preprocess buffer");

            preprocessBuffer.Handle = buffer;
            preprocessBuffer.Size = requirements.size;
        }

        return VulkanCast<vk::Device>(_device->GetNative()).getBufferAddress({ .buffer = preprocessBuffer.Handle });
    }

    void VulkanCommandList::DestroyPreprocessBuffers()
    {
        for (const PreprocessBuffer& preprocessBuffer : _preprocessBuffers)
        {
            vmaDestroyBuffer(static_cast<VulkanDevice*>(_device)->GetAllocator(), preprocessBuffer.Handle, preprocessBuffer.Allocation);
        }
        _preprocessBuffers.clear();
    }

    void VulkanCommandList::SetDescriptorHeaps(rhi::DescriptorHeap* descriptorHeap)
    {
        _boundDescriptorHeap = descriptorHeap;

        BindDescriptorHeap(vk::PipelineBindPoint::eGraphics, _graphicsPipelineLayout);
        BindDescriptorHeap(vk::PipelineBindPoint::eCompute, _computePipelineLayout);
    }

    void VulkanCommandList::SetDescriptorHeaps(const std::vector<rhi::DescriptorHeap*>& descriptorHeaps)
    {
        ASSERT(descriptorHeaps.size() <= 1, "Vulkan binds a single bindless heap per command list.");
        SetDescriptorHeaps(descriptorHeaps.empty() ? nullptr : descriptorHeaps.front());
    }

    void VulkanCommandList::BindStaticSamplers(vk::PipelineBindPoint bindPoint, vk::PipelineLayout layout)
    {
        const vk::DescriptorSet set = static_cast<VulkanDevice*>(_device)->GetStaticSamplerSet();
        _commandBuffer.bindDescriptorSets(bindPoint, layout, STATIC_SAMPLER_SET, set, {});
    }

    void VulkanCommandList::BindDescriptorHeap(vk::PipelineBindPoint bindPoint, vk::PipelineLayout layout)
    {
        // Copy queues support no bind points, and compute queues only the compute one
        const bool isSupported = (_type == CommandListType::Graphics) ||
            (_type == CommandListType::Compute && bindPoint == vk::PipelineBindPoint::eCompute);
        if (!_boundDescriptorHeap || !layout || !isSupported)
        {
            return;
        }

        const vk::DescriptorSet set = static_cast<VulkanDescriptorHeap*>(_boundDescriptorHeap)->GetDescriptorSet();
        ASSERT(set, "Only CBV_SRV_UAV descriptor heaps can be bound.");

        _commandBuffer.bindDescriptorSets(bindPoint, layout, 1, set, {});
    }

    void VulkanCommandList::SetGraphicsConstant(std::uint32_t index, std::uint32_t data, std::uint32_t offset)
    {
        PushConstants(_graphicsPipelineLayout, index, 1, &data, offset);
    }

    void VulkanCommandList::SetComputeConstant(std::uint32_t index, std::uint32_t data, std::uint32_t offset)
    {
        PushConstants(_computePipelineLayout, index, 1, &data, offset);
    }

    void VulkanCommandList::SetGraphicsConstants(std::uint32_t index, std::uint32_t numValues, const void* data, std::uint32_t offset)
    {
        PushConstants(_graphicsPipelineLayout, index, numValues, data, offset);
    }

    void VulkanCommandList::SetComputeConstants(std::uint32_t index, std::uint32_t numValues, const void* data, std::uint32_t offset)
    {
        PushConstants(_computePipelineLayout, index, numValues, data, offset);
    }

    void VulkanCommandList::PushConstants(vk::PipelineLayout layout, std::uint32_t index, std::uint32_t numValues, const void* data, std::uint32_t offset)
    {
        ASSERT(layout, "Setting root constants with no pipeline bound; set the pipeline state first.");
        // Root parameter 1 is the only root constant block, and it maps to the layout's single push constant range
        ASSERT(index == 1, "Only the root constants at root parameter 1 are supported.");
        FAIL(offset + numValues <= ROOT_CONSTANT_COUNT, "Root constant range is outside the root signature's constant slot.");

        // The range is declared for every stage, so every push has to name all of them.
        // The RHI counts offsets and sizes in 32-bit values; Vulkan counts bytes
        _commandBuffer.pushConstants(layout,
                                     vk::ShaderStageFlagBits::eAll,
                                     offset * sizeof(std::uint32_t),
                                     numValues * sizeof(std::uint32_t),
                                     data);
    }
    void VulkanCommandList::SetGraphicsCBV(std::uint32_t index, rhi::Buffer* buffer, std::uint64_t offset)
    {
        PushCBV(vk::PipelineBindPoint::eGraphics, _graphicsPipelineLayout, index, buffer, offset);
    }

    void VulkanCommandList::SetComputeCBV(std::uint32_t index, rhi::Buffer* buffer, std::uint64_t offset)
    {
        PushCBV(vk::PipelineBindPoint::eCompute, _computePipelineLayout, index, buffer, offset);
    }

    void VulkanCommandList::PushCBV(vk::PipelineBindPoint bindPoint, vk::PipelineLayout layout, std::uint32_t index, rhi::Buffer* buffer, std::uint64_t offset)
    {
        ASSERT(layout, "Setting a CBV with no pipeline bound; set the pipeline state first.");
        ASSERT(buffer, "Setting a CBV without a buffer.");
        // Root parameter 0 is the only root CBV, and it maps to binding 0 of set 0
        ASSERT(index == 0, "Only the b0 root CBV is supported.");

        // A D3D12 root CBV sees at most 64 KB (4096 float4s)
        constexpr vk::DeviceSize kMaxConstantBufferRange = 65536;

        const vk::DescriptorBufferInfo bufferInfo =
        {
            .buffer = VulkanCast<vk::Buffer>(buffer->GetNative()),
            .offset = offset,
            .range  = std::min<vk::DeviceSize>(buffer->GetSize() - offset, kMaxConstantBufferRange)
        };

        const vk::WriteDescriptorSet write =
        {
            .dstBinding      = 0,
            .descriptorCount = 1,
            .descriptorType  = vk::DescriptorType::eUniformBuffer,
            .pBufferInfo     = &bufferInfo
        };

        _commandBuffer.pushDescriptorSet(bindPoint, layout, 0, write);
    }
    void VulkanCommandList::SetGraphicsSRV(std::uint32_t, std::uint64_t) { NOT_IMPLEMENTED(); }
    void VulkanCommandList::SetComputeSRV(std::uint32_t, std::uint64_t)  { NOT_IMPLEMENTED(); }
    void VulkanCommandList::SetGraphicsUAV(std::uint32_t, std::uint64_t) { NOT_IMPLEMENTED(); }
    void VulkanCommandList::SetComputeUAV(std::uint32_t, std::uint64_t)  { NOT_IMPLEMENTED(); }
    void VulkanCommandList::SetGraphicsDescriptorTable(std::uint32_t, rhi::GPUDescriptor) { NOT_IMPLEMENTED(); }
    void VulkanCommandList::SetComputeDescriptorTable(std::uint32_t, rhi::GPUDescriptor)  { NOT_IMPLEMENTED(); }

    void VulkanCommandList::BeginEvent(const char* name, std::uint8_t)
    {
        const vk::DebugUtilsLabelEXT label = { .pLabelName = name };
        _commandBuffer.beginDebugUtilsLabelEXT(label);
    }

    void VulkanCommandList::EndEvent()
    {
        _commandBuffer.endDebugUtilsLabelEXT();
    }

    void VulkanCommandList::SetMarker(const char* name, std::uint8_t)
    {
        const vk::DebugUtilsLabelEXT label = { .pLabelName = name };
        _commandBuffer.insertDebugUtilsLabelEXT(label);
    }

    void VulkanCommandList::SetName(const std::string& name)
    {
        SetVulkanName(VulkanCast<vk::Device>(_device->GetNative()), _commandBuffer, name);
    }
} // namespace rhi::vulkan
