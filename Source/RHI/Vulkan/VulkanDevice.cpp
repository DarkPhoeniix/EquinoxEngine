
#include "RHI_PCH.h"

#include "VulkanDevice.h"

#include "VulkanBuffer.h"
#include "VulkanCommandList.h"
#include "VulkanCommandListPool.h"
#include "VulkanCommandQueue.h"
#include "VulkanCommandSignature.h"
#include "VulkanDescriptorHeap.h"
#include "VulkanHelpers.h"
#include "VulkanPipelineState.h"
#include "VulkanSwapChain.h"
#include "VulkanTexture.h"
#include "VulkanTimestampQuery.h"
#include "VulkanStatisticsQuery.h"
#include "VulkanFence.h"
#include "VulkanQueryHeap.h"

#include "BufferView.h"
#include "CommandListPool.h"
#include "CommandQueue.h"
#include "CommandSignature.h"
#include "DescriptorHeap.h"
#include "Fence.h"
#include "PipelineState.h"
#include "PipelineStates.h"
#include "QueryHeap.h"
#include "StatisticsQuery.h"
#include "SwapChain.h"
#include "TextureView.h"
#include "TimestampQuery.h"

#include "IGPUCrashTracker.h"

#include <vma/vk_mem_alloc.h>

VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

namespace rhi::vulkan
{
    namespace
    {
        // Instance-scoped extensions
        const std::vector<const char*> kInstanceExtensions =
        {
            vk::KHRSurfaceExtensionName,
            vk::KHRWin32SurfaceExtensionName,
#if ENABLE_DEVICE_DEBUG
            vk::EXTDebugUtilsExtensionName,
#endif // ENABLE_DEVICE_DEBUG
        };

        // Device-scoped extensions
        const std::vector<const char*> kDeviceExtensions =
        {
            vk::KHRSwapchainExtensionName,
            vk::KHRDynamicRenderingExtensionName,   // core in Vulkan 1.3
            vk::EXTDescriptorIndexingExtensionName, // core in Vulkan 1.2
            vk::EXTMutableDescriptorTypeExtensionName,
            vk::EXTDeviceGeneratedCommandsExtensionName, // Indirect commands that change bindings
        };

        // Instance-scoped validation layers
        const std::vector<const char*> kValidationLayers =
        {
#if ENABLE_DEVICE_DEBUG
            "VK_LAYER_KHRONOS_validation",
#endif // ENABLE_DEVICE_DEBUG
        };

        static VKAPI_ATTR vk::Bool32 VKAPI_CALL debugCallback(vk::DebugUtilsMessageSeverityFlagBitsEXT severity,
            vk::DebugUtilsMessageTypeFlagsEXT type,
            const vk::DebugUtilsMessengerCallbackDataEXT* pCallbackData,
            void*)
        {
            switch (severity)
            {
            case vk::DebugUtilsMessageSeverityFlagBitsEXT::eVerbose:
                LOG_DEBUG("Vulkan validation layer: type {} msg: {}", to_string(type), pCallbackData->pMessage);
                break;
            case vk::DebugUtilsMessageSeverityFlagBitsEXT::eInfo:
                LOG_INFO("Vulkan validation layer: type {} msg: {}", to_string(type), pCallbackData->pMessage);
                break;
            case vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning:
                LOG_WARNING("Vulkan validation layer: type {} msg: {}", to_string(type), pCallbackData->pMessage);
                break;
            case vk::DebugUtilsMessageSeverityFlagBitsEXT::eError:
                LOG_ERROR("Vulkan validation layer: type {} msg: {}", to_string(type), pCallbackData->pMessage);
                break;
            default:
                break;
            }

            return vk::False;
        }

        std::uint64_t GetDeviceLocalMemory(const vk::PhysicalDevice& physicalDevice)
        {
            std::uint64_t localMemory = 0;
            const vk::PhysicalDeviceMemoryProperties memoryProperties = physicalDevice.getMemoryProperties();

            for (std::uint32_t i = 0; i < memoryProperties.memoryHeapCount; ++i)
            {
                const vk::MemoryHeap& memoryHeap = memoryProperties.memoryHeaps[i];
                if ((memoryHeap.flags & vk::MemoryHeapFlagBits::eDeviceLocal) != vk::MemoryHeapFlags{})
                {
                    localMemory += memoryHeap.size;
                }
            }

            return localMemory;
        }

        // Integrated GPUs report shared system RAM as device-local, so memory size alone can't rank them above discrete GPUs
        std::uint32_t GetDeviceTypeRank(vk::PhysicalDeviceType deviceType)
        {
            switch (deviceType)
            {
            case vk::PhysicalDeviceType::eDiscreteGpu:
                return 3;
            case vk::PhysicalDeviceType::eIntegratedGpu:
                return 2;
            case vk::PhysicalDeviceType::eVirtualGpu:
                return 1;
            default:
                return 0;
            }
        }

        constexpr std::uint32_t kInvalidQueueFamily = std::uint32_t(-1);

        std::uint32_t FindQueueFamilyIndex(const std::vector<vk::QueueFamilyProperties>& families, vk::QueueFlags required, vk::QueueFlags avoided)
        {
            std::uint32_t result = kInvalidQueueFamily;

            for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(families.size()); ++i)
            {
                const vk::QueueFlags flags = families[i].queueFlags;
                if ((flags & required) != required)
                {
                    continue;
                }

                if ((flags & avoided) == vk::QueueFlags{})
                {
                    result = i;
                    break;
                }

                if (result == kInvalidQueueFamily)
                {
                    result = i;
                }
            }

            return result;
        }

        std::vector<vk::Sampler> CreateStaticSamplers(vk::Device device)
        {
            struct SamplerDesc
            {
                vk::Filter             filter;
                vk::SamplerMipmapMode  mipmapMode;
                vk::SamplerAddressMode addressMode;
                bool                   anisotropy;
                bool                   comparison;
            };

            // Matches UnifiedRootSignature static sampler declarations (s0..s12)
            const std::array<SamplerDesc, STATIC_SAMPLER_COUNT> descs =
            {{
                { vk::Filter::eNearest, vk::SamplerMipmapMode::eNearest, vk::SamplerAddressMode::eClampToEdge,    false, false }, // s0  PointClamp
                { vk::Filter::eNearest, vk::SamplerMipmapMode::eNearest, vk::SamplerAddressMode::eRepeat,         false, false }, // s1  PointWrap
                { vk::Filter::eNearest, vk::SamplerMipmapMode::eNearest, vk::SamplerAddressMode::eMirroredRepeat, false, false }, // s2  PointMirror
                { vk::Filter::eNearest, vk::SamplerMipmapMode::eNearest, vk::SamplerAddressMode::eClampToBorder,  false, false }, // s3  PointBorder
                { vk::Filter::eLinear,  vk::SamplerMipmapMode::eLinear,  vk::SamplerAddressMode::eClampToEdge,    false, false }, // s4  LinearClamp
                { vk::Filter::eLinear,  vk::SamplerMipmapMode::eLinear,  vk::SamplerAddressMode::eRepeat,         false, false }, // s5  LinearWrap
                { vk::Filter::eLinear,  vk::SamplerMipmapMode::eLinear,  vk::SamplerAddressMode::eMirroredRepeat, false, false }, // s6  LinearMirror
                { vk::Filter::eLinear,  vk::SamplerMipmapMode::eLinear,  vk::SamplerAddressMode::eClampToBorder,  false, false }, // s7  LinearBorder
                { vk::Filter::eLinear,  vk::SamplerMipmapMode::eLinear,  vk::SamplerAddressMode::eClampToEdge,    true,  false }, // s8  AnisotropicClamp
                { vk::Filter::eLinear,  vk::SamplerMipmapMode::eLinear,  vk::SamplerAddressMode::eRepeat,         true,  false }, // s9  AnisotropicWrap
                { vk::Filter::eLinear,  vk::SamplerMipmapMode::eLinear,  vk::SamplerAddressMode::eMirroredRepeat, true,  false }, // s10 AnisotropicMirror
                { vk::Filter::eLinear,  vk::SamplerMipmapMode::eLinear,  vk::SamplerAddressMode::eClampToBorder,  true,  false }, // s11 AnisotropicBorder
                { vk::Filter::eLinear,  vk::SamplerMipmapMode::eLinear,  vk::SamplerAddressMode::eClampToEdge,    false, true  }, // s12 ShadowComparisonClamp
            }};

            std::vector<vk::Sampler> samplers;
            samplers.reserve(descs.size());

            for (const auto& desc : descs)
            {
                const vk::SamplerCreateInfo createInfo =
                {
                    .magFilter               = desc.filter,
                    .minFilter               = desc.filter,
                    .mipmapMode              = desc.mipmapMode,
                    .addressModeU            = desc.addressMode,
                    .addressModeV            = desc.addressMode,
                    .addressModeW            = desc.addressMode,
                    .mipLodBias              = 0.0f,
                    .anisotropyEnable        = desc.anisotropy ? vk::True : vk::False,
                    .maxAnisotropy           = desc.anisotropy ? 16.0f : 1.0f,
                    .compareEnable           = desc.comparison ? vk::True : vk::False,
                    .compareOp               = desc.comparison ? vk::CompareOp::eLess : vk::CompareOp::eAlways,
                    .minLod                  = 0.0f,
                    .maxLod                  = vk::LodClampNone,
                    .borderColor             = vk::BorderColor::eFloatOpaqueBlack,
                    .unnormalizedCoordinates = vk::False
                };

                auto [result, sampler] = device.createSampler(createInfo);
                VK_CHECK(result, "Failed to create static sampler");
                samplers.push_back(sampler);
            }

            return samplers;
        }
    } // namespace unnamed

    VulkanDevice::VulkanDevice()
        : _instance(nullptr)
        , _physicalDevice(nullptr)
        , _logicalDevice(nullptr)
        , _allocator(nullptr)
        , _staticSamplerSetLayout(nullptr)
        , _staticSamplerPool(nullptr)
        , _staticSamplerSet(nullptr)
        , _swapChain(nullptr)
        , _graphicsQueue(nullptr)
        , _computeQueue(nullptr)
        , _copyQueue(nullptr)
#if ENABLE_DEVICE_DEBUG
        , _debugMessenger(nullptr)
#endif // ENABLE_DEVICE_DEBUG
        , _crashTracker(tracking::IGPUCrashTracker::Create())
    {
        _instance = CreateInstance();
#if ENABLE_DEVICE_DEBUG
        _debugMessenger = SetupDebugMessenger();
#endif // ENABLE_DEVICE_DEBUG
        _logicalDevice = CreateDevice();
        if (!_logicalDevice)
        {
            return;
        }

        _allocator = CreateAllocator();
        CreateStaticSamplerSet();

        LOG_INFO("Vulkan instance created successfully.");
    }

    VulkanDevice::VulkanDevice(VulkanDevice&& other) noexcept
        : _instance(std::exchange(other._instance, nullptr))
        , _physicalDevice(std::exchange(other._physicalDevice, nullptr))
        , _logicalDevice(std::exchange(other._logicalDevice, nullptr))
        , _staticSamplers(std::exchange(other._staticSamplers, {}))
        , _staticSamplerSetLayout(std::exchange(other._staticSamplerSetLayout, nullptr))
        , _staticSamplerPool(std::exchange(other._staticSamplerPool, nullptr))
        , _staticSamplerSet(std::exchange(other._staticSamplerSet, nullptr))
        , _graphicsQueue(std::exchange(other._graphicsQueue, nullptr))
        , _computeQueue(std::exchange(other._computeQueue, nullptr))
        , _copyQueue(std::exchange(other._copyQueue, nullptr))
#if ENABLE_DEVICE_DEBUG
        , _debugMessenger(std::exchange(other._debugMessenger, nullptr))
#endif // ENABLE_DEVICE_DEBUG
    {
    }

    VulkanDevice::~VulkanDevice()
    {
        if (_logicalDevice)
        {
            const vk::Result waitResult = _logicalDevice.waitIdle();
            VK_CHECK(waitResult, "Failed to wait for device idle before destruction");

            if (_allocator)
            {
                vmaDestroyAllocator(_allocator);
            }

            // The set is freed together with its pool
            _logicalDevice.destroyDescriptorPool(_staticSamplerPool);
            _logicalDevice.destroyDescriptorSetLayout(_staticSamplerSetLayout);
            for (vk::Sampler sampler : _staticSamplers)
            {
                _logicalDevice.destroySampler(sampler);
            }

            _logicalDevice.destroy();
        }
#if ENABLE_DEVICE_DEBUG
        if (_debugMessenger)
        {
            _instance.destroyDebugUtilsMessengerEXT(_debugMessenger);
        }
#endif // ENABLE_DEVICE_DEBUG
        if (_instance)
        {
            _instance.destroy();
        }
    }

    VulkanDevice& VulkanDevice::operator=(VulkanDevice&& other) noexcept
    {
        if (this != &other)
        {
            _instance = std::exchange(other._instance, nullptr);
            _physicalDevice = std::exchange(other._physicalDevice, nullptr);
            _logicalDevice = std::exchange(other._logicalDevice, nullptr);
            _staticSamplers = std::exchange(other._staticSamplers, {});
            _staticSamplerSetLayout = std::exchange(other._staticSamplerSetLayout, nullptr);
            _staticSamplerPool = std::exchange(other._staticSamplerPool, nullptr);
            _staticSamplerSet = std::exchange(other._staticSamplerSet, nullptr);
            _graphicsQueue = std::exchange(other._graphicsQueue, nullptr);
            _computeQueue = std::exchange(other._computeQueue, nullptr);
            _copyQueue = std::exchange(other._copyQueue, nullptr);
#if ENABLE_DEVICE_DEBUG
            _debugMessenger = std::exchange(other._debugMessenger, nullptr);
#endif // ENABLE_DEVICE_DEBUG
        }

        return *this;
    }

    BackendAPI VulkanDevice::GetBackend() const
    {
        return BackendAPI::Vulkan;
    }

    bool VulkanDevice::IsEnhancedBarriersSupported()
    {
        NOT_IMPLEMENTED();
        return false;
    }

    void VulkanDevice::BindSwapChain(SwapChain* swapChain)
    {
        _swapChain = swapChain;
    }

    CommandQueue* VulkanDevice::GetGraphicsQueue()
    {
        return _graphicsQueue.get();
    }

    CommandQueue* VulkanDevice::GetComputeQueue()
    {
        return _computeQueue.get();
    }

    CommandQueue* VulkanDevice::GetCopyQueue()
    {
        return _copyQueue.get();
    }

    void VulkanDevice::OnResize(std::uint32_t width, std::uint32_t height)
    {
        _swapChain->OnResize(width, height);
    }

    std::shared_ptr<Texture> VulkanDevice::GetBackBuffer()
    {
        return _swapChain->GetBackBuffer();
    }

    void VulkanDevice::Present()
    {
        _swapChain->Present();
    }

    std::shared_ptr<Buffer> VulkanDevice::CreateBuffer(const BufferDescription& description, ResourceState initialState, const std::string& name)
    {
        return std::unique_ptr<Buffer>(new VulkanBuffer(this, _allocator, description, initialState, name));
    }

    std::shared_ptr<Buffer> VulkanDevice::CreateBuffer(void* nativePtr, const std::string& name)
    {
        return std::unique_ptr<Buffer>(new VulkanBuffer(this, VulkanCast<vk::Buffer>(nativePtr), name));
    }

    std::shared_ptr<Texture> VulkanDevice::CreateTexture(const TextureDescription& description, ResourceState initialState, const std::string& name)
    {
        return std::unique_ptr<Texture>(new VulkanTexture(this, _allocator, description, initialState, name));
    }

    std::shared_ptr<Texture> VulkanDevice::CreateTexture(void* nativePtr, const std::string& name)
    {
        return std::unique_ptr<Texture>(new VulkanTexture(this, VulkanCast<vk::Image>(nativePtr), name));
    }

    std::unique_ptr<CommandList> VulkanDevice::CreateCommandList(CommandListType type, const std::string& name)
    {
        return std::unique_ptr<CommandList>(new VulkanCommandList(this, type, name));
    }

    std::unique_ptr<CommandListPool> VulkanDevice::CreateCommandListPool()
    {
        return std::unique_ptr<CommandListPool>(new VulkanCommandListPool(this));
    }

    std::unique_ptr<DescriptorHeap> VulkanDevice::CreateDescriptorHeap(const DescriptorHeapDescription& description, const std::string& name)
    {
        return std::unique_ptr<DescriptorHeap>(new VulkanDescriptorHeap(this, description, name));
    }

    std::unique_ptr<QueryHeap> VulkanDevice::CreateQueryHeap(const QueryHeapDescription& description, const std::string& name)
    {
        return std::unique_ptr<QueryHeap>(new VulkanQueryHeap(this, description, name));
    }

    std::unique_ptr<Fence> VulkanDevice::CreateFence(std::uint64_t initialValue)
    {
        return std::unique_ptr<Fence>(new VulkanFence(this, initialValue));
    }

    std::unique_ptr<StatisticsQuery> VulkanDevice::CreateStatisticsQuery(const std::string& name)
    {
        return std::unique_ptr<StatisticsQuery>(new VulkanStatisticsQuery(this, name));
    }

    std::unique_ptr<TimestampQuery> VulkanDevice::CreateTimestampQuery(std::uint32_t timestampsCount, const std::string& name)
    {
        return std::unique_ptr<TimestampQuery>(new VulkanTimestampQuery(this, timestampsCount, name));
    }

    std::unique_ptr<CommandSignature> VulkanDevice::CreateCommandSignature(const std::vector<IndirectArgumentDescription>& arguments, PipelineState* pipelineState, const std::string& name)
    {
        return std::unique_ptr<CommandSignature>(new VulkanCommandSignature(this, arguments, pipelineState, name));
    }

    std::unique_ptr<SwapChain> VulkanDevice::CreateSwapChain(void* windowHandle, std::uint32_t width, std::uint32_t height, bool vSync)
    {
        return std::unique_ptr<SwapChain>(new VulkanSwapChain(this, (HWND)windowHandle, width, height, vSync));
    }

    std::unique_ptr<PipelineState> VulkanDevice::CreatePipelineState(const std::string& filepath)
    {
        return std::unique_ptr<PipelineState>(new VulkanPipelineState(this, filepath));
    }

    void VulkanDevice::CreateBufferView(const BufferView& view, CPUDescriptor& descriptor)
    {
        switch (view.GetType())
        {
        case ResourceViewType::CBV:
            CreateBufferCBV(view, descriptor);
            break;
        case ResourceViewType::SRV:
            CreateBufferSRV(view, descriptor);
            break;
        case ResourceViewType::UAV:
            CreateBufferUAV(view, descriptor);
            break;
        default:
            UNREACHABLE("Unsupported buffer view type.");
            break;
        }
    }

    void VulkanDevice::CreateBufferSRV(std::shared_ptr<Buffer> resource, CPUDescriptor& descriptor)
    {
        BufferView view(resource.get(),
            ResourceViewType::SRV,
            resource->GetSize(),
            0,
            0,
            resource->GetElementCount(),
            resource->GetStride());

        CreateBufferSRV(view, descriptor);
    }

    void VulkanDevice::CreateBufferCBV(std::shared_ptr<Buffer> resource, CPUDescriptor& descriptor)
    {
        BufferView view(resource.get(),
            ResourceViewType::CBV,
            resource->GetSize(),
            0,
            0,
            resource->GetElementCount(),
            resource->GetStride());

        CreateBufferCBV(view, descriptor);
    }

    void VulkanDevice::CreateBufferUAV(std::shared_ptr<Buffer> resource, CPUDescriptor& descriptor, std::shared_ptr<Buffer> counterResource)
    {
        // A buffer declared with a UAV counter offset keeps the counter inside itself, unless a separate counter resource is given
        const bool hasOwnCounter = !counterResource && resource->GetUAVCounterOffset() != std::uint32_t(-1);

        BufferView view(resource.get(),
            ResourceViewType::UAV,
            resource->GetSize(),
            0,
            0,
            resource->GetElementCount(),
            resource->GetStride(),
            hasOwnCounter ? resource.get() : counterResource.get(),
            hasOwnCounter ? resource->GetUAVCounterOffset() : 0);

        CreateBufferUAV(view, descriptor);
    }

    void VulkanDevice::CreateTextureView(const TextureView& view, CPUDescriptor& descriptor)
    {
        switch (view.GetType())
        {
        case ResourceViewType::RTV:
            CreateTextureRTV(view, descriptor);
            break;
        case ResourceViewType::DSV:
            CreateTextureDSV(view, descriptor);
            break;
        case ResourceViewType::SRV:
            CreateTextureSRV(view, descriptor);
            break;
        case ResourceViewType::UAV:
            CreateTextureUAV(view, descriptor);
            break;
        default:
            UNREACHABLE("Unsupported texture view type.");
            break;
        }
    }

    void VulkanDevice::CreateTextureRTV(std::shared_ptr<Texture> texture, CPUDescriptor& descriptor)
    {
        TextureView view(texture.get(),
            ResourceViewType::RTV,
            texture->GetDescription().Dimension,
            0,
            texture->GetMipLevels(),
            0,
            0,
            texture->GetDepthOrArraySize());

        CreateTextureRTV(view, descriptor);
    }

    void VulkanDevice::CreateTextureDSV(std::shared_ptr<Texture> texture, CPUDescriptor& descriptor)
    {
        TextureView view(texture.get(),
            ResourceViewType::DSV,
            texture->GetDescription().Dimension,
            0,
            texture->GetMipLevels(),
            0,
            0,
            texture->GetDepthOrArraySize());

        CreateTextureDSV(view, descriptor);
    }

    void VulkanDevice::CreateTextureSRV(std::shared_ptr<Texture> texture, CPUDescriptor& descriptor)
    {
        TextureView view(texture.get(),
            ResourceViewType::SRV,
            texture->GetDescription().Dimension,
            0,
            texture->GetMipLevels(),
            0,
            0,
            texture->GetDepthOrArraySize());

        CreateTextureSRV(view, descriptor);
    }

    void VulkanDevice::CreateTextureUAV(std::shared_ptr<Texture> texture, CPUDescriptor& descriptor)
    {
        TextureView view(texture.get(),
            ResourceViewType::UAV,
            texture->GetDescription().Dimension,
            0,
            texture->GetMipLevels(),
            0,
            0,
            texture->GetDepthOrArraySize());

        CreateTextureUAV(view, descriptor);
    }

    void VulkanDevice::CreateBufferSRV(const BufferView& view, CPUDescriptor& descriptor)
    {
        auto* heap = static_cast<VulkanDescriptorHeap*>(descriptor.Heap);
        ASSERT(heap, "Descriptor was not issued by a heap.");

        heap->WriteBufferDescriptor(static_cast<std::uint32_t>(descriptor.ptr),
            VulkanCast<vk::Buffer>(view.GetBuffer()->GetNative()),
            view.GetOffset(),
            view.GetSize(),
            vk::DescriptorType::eStorageBuffer);
    }

    void VulkanDevice::CreateBufferCBV(const BufferView& view, CPUDescriptor& descriptor)
    {
        auto* heap = static_cast<VulkanDescriptorHeap*>(descriptor.Heap);
        ASSERT(heap, "Descriptor was not issued by a heap.");

        heap->WriteBufferDescriptor(static_cast<std::uint32_t>(descriptor.ptr),
            VulkanCast<vk::Buffer>(view.GetBuffer()->GetNative()),
            view.GetOffset(),
            view.GetSize(),
            vk::DescriptorType::eUniformBuffer);
    }

    void VulkanDevice::CreateBufferUAV(const BufferView& view, CPUDescriptor& descriptor)
    {
        auto* heap = static_cast<VulkanDescriptorHeap*>(descriptor.Heap);
        ASSERT(heap, "Descriptor was not issued by a heap.");

        const std::uint32_t slot = static_cast<std::uint32_t>(descriptor.ptr);
        heap->WriteBufferDescriptor(slot,
            VulkanCast<vk::Buffer>(view.GetBuffer()->GetNative()),
            view.GetOffset(),
            view.GetSize(),
            vk::DescriptorType::eStorageBuffer);

        if (view.GetCounterResource())
        {
            heap->WriteCounterDescriptor(slot, VulkanCast<vk::Buffer>(view.GetCounterResource()->GetNative()), view.GetUAVCounterOffset());
        }
    }

    void VulkanDevice::CreateTextureRTV(const TextureView& view, CPUDescriptor& descriptor)
    {
        auto* heap = static_cast<VulkanDescriptorHeap*>(descriptor.Heap);
        ASSERT(heap, "Descriptor was not issued by a heap.");

        heap->SetImageView(static_cast<std::uint32_t>(descriptor.ptr),
            CreateImageView(view),
            { view.GetTexture()->GetWidth(), view.GetTexture()->GetHeight() },
            std::max(view.GetArraySize(), 1u));
    }

    void VulkanDevice::CreateTextureDSV(const TextureView& view, CPUDescriptor& descriptor)
    {
        auto* heap = static_cast<VulkanDescriptorHeap*>(descriptor.Heap);
        ASSERT(heap, "Descriptor was not issued by a heap.");

        heap->SetImageView(static_cast<std::uint32_t>(descriptor.ptr),
            CreateImageView(view),
            { view.GetTexture()->GetWidth(), view.GetTexture()->GetHeight() },
            std::max(view.GetArraySize(), 1u));
    }

    void VulkanDevice::CreateTextureSRV(const TextureView& view, CPUDescriptor& descriptor)
    {
        auto* heap = static_cast<VulkanDescriptorHeap*>(descriptor.Heap);
        ASSERT(heap, "Descriptor was not issued by a heap.");

        heap->WriteImageDescriptor(static_cast<std::uint32_t>(descriptor.ptr),
            CreateImageView(view),
            GetVkDescriptorImageLayout(ResourceViewType::SRV, view.GetFormat()),
            vk::DescriptorType::eSampledImage);
    }

    void VulkanDevice::CreateTextureUAV(const TextureView& view, CPUDescriptor& descriptor)
    {
        auto* heap = static_cast<VulkanDescriptorHeap*>(descriptor.Heap);
        ASSERT(heap, "Descriptor was not issued by a heap.");

        heap->WriteImageDescriptor(static_cast<std::uint32_t>(descriptor.ptr),
            CreateImageView(view),
            GetVkDescriptorImageLayout(ResourceViewType::UAV, view.GetFormat()),
            vk::DescriptorType::eStorageImage);
    }

    vk::ImageView VulkanDevice::CreateImageView(const TextureView& view)
    {
        const std::uint32_t arraySize = view.GetArraySize();

        // Only shader resource views span several mips, the other ones select a single mip slice
        const bool isShaderResource = view.GetType() == ResourceViewType::SRV;
        const std::uint32_t mipLevels = view.GetMipLevels() > 0 ? view.GetMipLevels() : vk::RemainingMipLevels;

        const vk::ImageViewCreateInfo createInfo =
        {
            .image = VulkanCast<vk::Image>(view.GetTexture()->GetNative()),
            .viewType = GetVkImageViewType(view.GetDimension(), view.GetType(), arraySize),
            .format = GetVkFormat(view.GetFormat()),
            .subresourceRange =
            {
                .aspectMask = GetVkImageAspect(view.GetFormat()),
                .baseMipLevel = isShaderResource ? view.GetMostDetailedMip() : view.GetMipSlice(),
                .levelCount = isShaderResource ? mipLevels : 1,
                .baseArrayLayer = view.GetFirstArraySlice(),
                .layerCount = arraySize > 0 ? arraySize : 1
            }
        };

        auto [result, imageView] = _logicalDevice.createImageView(createInfo);
        VK_CHECK(result, "Failed to create image view");

        return imageView;
    }

    std::uint32_t VulkanDevice::GetDescriptorHandleIncrementSize(DescriptorHeapType) const
    {
        return 1;
    }

    AllocationInfo VulkanDevice::GetAllocationInfo(const BufferDescription& description) const
    {
		const vk::BufferCreateInfo bufferCreateInfo = GetVkBufferCreateInfo(description);
        const vk::DeviceBufferMemoryRequirements bufferRequirements =
        {
            .pCreateInfo = &bufferCreateInfo
        };
        const vk::MemoryRequirements requirements = _logicalDevice.getBufferMemoryRequirements(bufferRequirements).memoryRequirements;

        AllocationInfo info =
        {
            .SizeInBytes = requirements.size,
            .Alignment = requirements.alignment
        };

        return info;
    }

    AllocationInfo VulkanDevice::GetAllocationInfo(const TextureDescription& description) const
    {
		const vk::ImageCreateInfo imageCreateInfo = GetVkImageCreateInfo(description);
		const vk::DeviceImageMemoryRequirements imageRequirements =
		{
			.pCreateInfo = &imageCreateInfo
		};
        const vk::MemoryRequirements requirements = _logicalDevice.getImageMemoryRequirements(imageRequirements).memoryRequirements;

        AllocationInfo info =
		{
			.SizeInBytes = requirements.size,
			.Alignment = requirements.alignment
		};
	
        return info;
    }

    const AdapterInfo& VulkanDevice::QueryAdapterInfo()
    {
        NOT_IMPLEMENTED();
        return {};
    }

    AllocatorStats VulkanDevice::QueryAllocatorStats() const
    {
        NOT_IMPLEMENTED();
        return AllocatorStats();
    }

    tracking::IGPUCrashTracker* VulkanDevice::GetCrashTracker()
    {
        return _crashTracker.get();
    }

    void* VulkanDevice::GetNative() const
    {
        return VulkanNative(_logicalDevice);
    }

    vk::Instance VulkanDevice::GetVulkanInstance() const
    {
        return _instance;
    }

    vk::PhysicalDevice VulkanDevice::GetPhysicalDevice() const
    {
        return _physicalDevice;
    }

    VmaAllocator VulkanDevice::GetAllocator() const
    {
        return _allocator;
    }

    SwapChain* VulkanDevice::GetSwapChain() const
    {
        return _swapChain;
    }

    vk::DescriptorSetLayout VulkanDevice::GetStaticSamplerSetLayout() const
    {
        return _staticSamplerSetLayout;
    }

    vk::DescriptorSet VulkanDevice::GetStaticSamplerSet() const
    {
        return _staticSamplerSet;
    }

    void VulkanDevice::CreateStaticSamplerSet()
    {
        _staticSamplers = CreateStaticSamplers(_logicalDevice);

        std::array<vk::DescriptorSetLayoutBinding, STATIC_SAMPLER_COUNT> bindings;
        for (std::uint32_t i = 0; i < STATIC_SAMPLER_COUNT; ++i)
        {
            bindings[i] =
            {
                .binding            = i,
                .descriptorType     = vk::DescriptorType::eSampler,
                .descriptorCount    = 1,
                .stageFlags         = vk::ShaderStageFlagBits::eAll,
                .pImmutableSamplers = &_staticSamplers[i]
            };
        }

        const vk::DescriptorSetLayoutCreateInfo layoutInfo =
        {
            .bindingCount = static_cast<std::uint32_t>(bindings.size()),
            .pBindings    = bindings.data()
        };

        auto [layoutResult, layout] = _logicalDevice.createDescriptorSetLayout(layoutInfo);
        VK_CHECK(layoutResult, "Failed to create the static sampler descriptor set layout");
        _staticSamplerSetLayout = layout;

        const vk::DescriptorPoolSize poolSize = { .type = vk::DescriptorType::eSampler, .descriptorCount = STATIC_SAMPLER_COUNT };
        const vk::DescriptorPoolCreateInfo poolInfo =
        {
            .maxSets       = 1,
            .poolSizeCount = 1,
            .pPoolSizes    = &poolSize
        };

        auto [poolResult, pool] = _logicalDevice.createDescriptorPool(poolInfo);
        VK_CHECK(poolResult, "Failed to create the static sampler descriptor pool");
        _staticSamplerPool = pool;

        // In a regular set immutable samplers are part of the layout, so the set needs no writes
        const vk::DescriptorSetAllocateInfo setInfo =
        {
            .descriptorPool     = _staticSamplerPool,
            .descriptorSetCount = 1,
            .pSetLayouts        = &_staticSamplerSetLayout
        };

        auto [setResult, sets] = _logicalDevice.allocateDescriptorSets(setInfo);
        VK_CHECK(setResult, "Failed to allocate the static sampler descriptor set");
        _staticSamplerSet = sets.front();
        SetVulkanName(_logicalDevice, _staticSamplerSet, "static_samplers");
    }

    vk::Instance VulkanDevice::CreateInstance()
    {
        VULKAN_HPP_DEFAULT_DISPATCHER.init();

        EnumerateExtensions();

        if (!CheckLayersSupport(kValidationLayers))
        {
            LOG_ERROR("Required Vulkan layers are not supported.");
            return nullptr;
        }

        if (!CheckExtensionsSupport(kInstanceExtensions))
        {
            LOG_ERROR("Required Vulkan instance extensions are not supported.");
            return nullptr;
        }

        constexpr vk::ApplicationInfo appInfo =
        { 
            .pApplicationName = "Equinox Engine",
            .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
            .pEngineName = "Equinox Engine",
            .engineVersion = VK_MAKE_VERSION(1, 0, 0),
            .apiVersion = vk::ApiVersion14
        };

        const vk::InstanceCreateInfo createInfo =
        {
            .pApplicationInfo = &appInfo,
            .enabledLayerCount = static_cast<std::uint32_t>(kValidationLayers.size()),
            .ppEnabledLayerNames = kValidationLayers.data(),
            .enabledExtensionCount = static_cast<std::uint32_t>(kInstanceExtensions.size()),
            .ppEnabledExtensionNames = kInstanceExtensions.data()
        };

        auto [result, instance] = vk::createInstance(createInfo);
        VK_CHECK(result, "Failed to create Vulkan instance");

        VULKAN_HPP_DEFAULT_DISPATCHER.init(instance);

        return instance;
    }

    vk::Device VulkanDevice::CreateDevice()
    {
        auto [enumerateResult, physicalDevices] = _instance.enumeratePhysicalDevices();
        VK_CHECK(enumerateResult, "Failed to enumerate Vulkan physical devices");

        std::uint32_t bestTypeRank = 0;
        std::uint64_t maxMemory = 0;

        for (auto& physicalDevice : physicalDevices)
        {
            vk::PhysicalDeviceProperties properties = physicalDevice.getProperties();

            if (properties.deviceType == vk::PhysicalDeviceType::eCpu)
            {
                continue; // Skip software adapters
            }

            if (!CheckFeatureSupport(physicalDevice))
            {
                continue; // Skip devices that do not support required features
            }

            // The device type is favored, then the largest device-local memory
            const std::uint32_t typeRank = GetDeviceTypeRank(properties.deviceType);
            const std::uint64_t memory = GetDeviceLocalMemory(physicalDevice);
            if (!_physicalDevice || typeRank > bestTypeRank || (typeRank == bestTypeRank && memory > maxMemory))
            {
                bestTypeRank = typeRank;
                maxMemory = memory;
                _physicalDevice = physicalDevice;
            }
        }
        if (!_physicalDevice)
        {
            LOG_CRITICAL("No Vulkan physical device supports the required feature set.");
            return nullptr;
        }

        LOG_INFO("Selected Vulkan device: {}", _physicalDevice.getProperties().deviceName.data());

        const std::vector<vk::QueueFamilyProperties> queueFamilyProperties = _physicalDevice.getQueueFamilyProperties();

        const std::uint32_t graphicsQueueFamilyIndex = FindQueueFamilyIndex(queueFamilyProperties, vk::QueueFlagBits::eGraphics, {});
        if (graphicsQueueFamilyIndex == kInvalidQueueFamily)
        {
            LOG_CRITICAL("Selected Vulkan device exposes no graphics queue family.");
            return nullptr;
        }

        std::uint32_t computeQueueFamilyIndex = FindQueueFamilyIndex(queueFamilyProperties, vk::QueueFlagBits::eCompute, vk::QueueFlagBits::eGraphics);
        if (computeQueueFamilyIndex == kInvalidQueueFamily)
        {
            computeQueueFamilyIndex = graphicsQueueFamilyIndex;
        }

        std::uint32_t copyQueueFamilyIndex = FindQueueFamilyIndex(queueFamilyProperties, vk::QueueFlagBits::eTransfer, vk::QueueFlagBits::eGraphics | vk::QueueFlagBits::eCompute);
        if (copyQueueFamilyIndex == kInvalidQueueFamily)
        {
            copyQueueFamilyIndex = graphicsQueueFamilyIndex;
        }

        constexpr float queuePriority = 1.0f;
        std::vector<vk::DeviceQueueCreateInfo> queueCreateInfos;
        for (std::uint32_t queueFamilyIndex : { graphicsQueueFamilyIndex, computeQueueFamilyIndex, copyQueueFamilyIndex })
        {
            const auto isAlreadyRequested = [queueFamilyIndex](const vk::DeviceQueueCreateInfo& info)
            {
                return info.queueFamilyIndex == queueFamilyIndex;
            };

            if (std::ranges::none_of(queueCreateInfos, isAlreadyRequested))
            {
                queueCreateInfos.push_back(
                {
                    .queueFamilyIndex = queueFamilyIndex,
                    .queueCount = 1,
                    .pQueuePriorities = &queuePriority
                });
            }
        }

        vk::StructureChain<vk::PhysicalDeviceFeatures2,
            vk::PhysicalDeviceVulkan11Features,
            vk::PhysicalDeviceVulkan12Features,
            vk::PhysicalDeviceVulkan13Features,
            vk::PhysicalDeviceVulkan14Features,
            vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT,
            vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT,
            vk::PhysicalDeviceDeviceGeneratedCommandsFeaturesEXT>
            featureChain = {
                {.features = {
                    .geometryShader = true,            // Debug draw and point light shadow passes
                    .samplerAnisotropy = true,         // Static samplers s8..s11
                    .pipelineStatisticsQuery = true,
                    .shaderStorageImageReadWithoutFormat = true,  // RWTextures are compiled without a format
                    .shaderStorageImageWriteWithoutFormat = true
                } },
                {.shaderDrawParameters = true},        // Enable shader draw parameters from Vulkan 1.1
                {                                      // Descriptor indexing, required by the bindless heap
                    .descriptorIndexing = true,
                    .shaderSampledImageArrayNonUniformIndexing = true,
                    .shaderStorageBufferArrayNonUniformIndexing = true,
                    .shaderStorageImageArrayNonUniformIndexing = true,
                    .descriptorBindingUniformBufferUpdateAfterBind = true,
                    .descriptorBindingSampledImageUpdateAfterBind = true,
                    .descriptorBindingStorageImageUpdateAfterBind = true,
                    .descriptorBindingStorageBufferUpdateAfterBind = true,
                    .descriptorBindingUpdateUnusedWhilePending = true,
                    .descriptorBindingPartiallyBound = true,
                    .descriptorBindingVariableDescriptorCount = true,
                    .runtimeDescriptorArray = true,
                    .scalarBlockLayout = true,         // Shaders are compiled with -fvk-use-dx-layout
                    .timelineSemaphore = true,
                    .bufferDeviceAddress = true
                },
                {                                      // Vulkan 1.3
                    .robustImageAccess = true,         // Reads outside of an image return zero, as in D3D12 (FXAA relies on it)
                    .shaderDemoteToHelperInvocation = true, // HLSL discard
                    .synchronization2 = true,          // Sync2 barriers and submits
                    .dynamicRendering = true
                },
                {                                      // Vulkan 1.4
                    .bresenhamLines = true,            // Lines cover the same pixels as in D3D12
                    .maintenance5 = true,              // Buffer usage flags of device generated commands
                    .pushDescriptor = true             // Root CBVs (b0) are pushed into set 0
                },
                {.extendedDynamicState = true},        // Enable extended dynamic state from the extension
                {.mutableDescriptorType = true},       // One descriptor array holding mixed types
                {.deviceGeneratedCommands = true}      // Indirect draws that change buffers and root constants (shadow passes)
        };

        vk::DeviceCreateInfo deviceCreateInfo = 
        {
            .pNext = &featureChain.get<vk::PhysicalDeviceFeatures2>(),
            .queueCreateInfoCount = static_cast<std::uint32_t>(queueCreateInfos.size()),
            .pQueueCreateInfos = queueCreateInfos.data(),
            .enabledExtensionCount = static_cast<uint32_t>(kDeviceExtensions.size()),
            .ppEnabledExtensionNames = kDeviceExtensions.data()
        };

        auto [createResult, device] = _physicalDevice.createDevice(deviceCreateInfo);
        VK_CHECK(createResult, "Failed to create Vulkan logical device");

        VULKAN_HPP_DEFAULT_DISPATCHER.init(device);

        _logicalDevice = device;
        _graphicsQueue = std::unique_ptr<VulkanCommandQueue>(new VulkanCommandQueue(this, rhi::CommandListType::Graphics, graphicsQueueFamilyIndex));
        _computeQueue  = std::unique_ptr<VulkanCommandQueue>(new VulkanCommandQueue(this, rhi::CommandListType::Compute, computeQueueFamilyIndex));
        _copyQueue     = std::unique_ptr<VulkanCommandQueue>(new VulkanCommandQueue(this, rhi::CommandListType::Copy, copyQueueFamilyIndex));

        return device;
    }

    VmaAllocator VulkanDevice::CreateAllocator()
    {
        VmaVulkanFunctions functions = {};
        functions.vkGetInstanceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr;
        functions.vkGetDeviceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;

        VmaAllocatorCreateInfo createInfo = {};
        createInfo.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
        createInfo.physicalDevice = _physicalDevice;
        createInfo.device = _logicalDevice;
        createInfo.instance = _instance;
        createInfo.vulkanApiVersion = VK_API_VERSION_1_4;
        createInfo.pVulkanFunctions = &functions;

        VmaAllocator allocator = nullptr;
        VkResult result = vmaCreateAllocator(&createInfo, &allocator);
        VK_CHECK(static_cast<vk::Result>(result), "Failed to create Vulkan memory allocator");

        return allocator;
    }

#if ENABLE_DEVICE_DEBUG
    vk::DebugUtilsMessengerEXT VulkanDevice::SetupDebugMessenger()
    {
        using Severity = vk::DebugUtilsMessageSeverityFlagBitsEXT;
        using Type = vk::DebugUtilsMessageTypeFlagBitsEXT;

        const vk::DebugUtilsMessengerCreateInfoEXT createInfo =
        {
            .messageSeverity = Severity::eVerbose | Severity::eInfo | Severity::eWarning | Severity::eError,
            .messageType = Type::eGeneral | Type::eValidation | Type::ePerformance,
            .pfnUserCallback = debugCallback,
        };

        auto [result, debugMessenger] = _instance.createDebugUtilsMessengerEXT(createInfo);
        VK_CHECK(result, "Failed to create Vulkan debug messenger");

        return debugMessenger;
    }
#endif // ENABLE_DEVICE_DEBUG

    void VulkanDevice::EnumerateExtensions() const
    {
        auto [result, availableExtensions] = vk::enumerateInstanceExtensionProperties();
        VK_CHECK(result, "Failed to enumerate Vulkan instance extensions");

        LOG_DEBUG("Available Vulkan Extensions:");
        for (const auto& extension : availableExtensions)
        {
            LOG_DEBUG(" - {}", extension.extensionName.data());
        }
    }

    bool VulkanDevice::CheckExtensionsSupport(const std::vector<const char*>& extensions) const
    {
        auto [result, availableExtensions] = vk::enumerateInstanceExtensionProperties();
        VK_CHECK(result, "Failed to enumerate Vulkan instance extensions");

        auto unsupportedExtensionIt = std::find_if(extensions.begin(), extensions.end(),
            [&](const char* extension) {
                return std::none_of(availableExtensions.begin(), availableExtensions.end(),
                    [&](const vk::ExtensionProperties& availableExtension) {
                        return strcmp(extension, availableExtension.extensionName) == 0;
                    });
            });

        if (unsupportedExtensionIt != extensions.end())
        {
            LOG_ERROR("Unsupported Vulkan extension: {}", *unsupportedExtensionIt);
            return false;
        }

        return true;
    }

    bool VulkanDevice::CheckLayersSupport(const std::vector<const char*>& layers) const
    {
        auto [result, availableLayers] = vk::enumerateInstanceLayerProperties();
        VK_CHECK(result, "Failed to enumerate Vulkan instance layers");

        auto unsupportedLayerIt = std::find_if(layers.begin(), layers.end(),
            [&](const char* layer) {
                return std::none_of(availableLayers.begin(), availableLayers.end(),
                    [&](const vk::LayerProperties& availableLayer) {
                        return strcmp(layer, availableLayer.layerName) == 0;
                    });
            });

        if (unsupportedLayerIt != layers.end())
        {
            LOG_ERROR("Unsupported Vulkan layer: {}", *unsupportedLayerIt);
            return false;
        }

        return true;
    }

    bool VulkanDevice::CheckFeatureSupport(const vk::PhysicalDevice& physicalDevice) const
    {
        auto features = physicalDevice.template getFeatures2<
            vk::PhysicalDeviceFeatures2,
            vk::PhysicalDeviceVulkan11Features,
            vk::PhysicalDeviceVulkan12Features,
            vk::PhysicalDeviceVulkan13Features,
            vk::PhysicalDeviceVulkan14Features,
            vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT,
            vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT,
            vk::PhysicalDeviceDeviceGeneratedCommandsFeaturesEXT>();

        const auto& vulkan11 = features.template get<vk::PhysicalDeviceVulkan11Features>();
        const auto& vulkan12 = features.template get<vk::PhysicalDeviceVulkan12Features>();
        const auto& vulkan13 = features.template get<vk::PhysicalDeviceVulkan13Features>();
        const auto& vulkan14 = features.template get<vk::PhysicalDeviceVulkan14Features>();
        const auto& dynamicState = features.template get<vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT>();
        const auto& mutableType = features.template get<vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT>();
        const auto& generatedCommands = features.template get<vk::PhysicalDeviceDeviceGeneratedCommandsFeaturesEXT>();
        const auto& core = features.template get<vk::PhysicalDeviceFeatures2>().features;

        const std::array<std::pair<const char*, bool>, 25> required =
        {{
            { "shaderDrawParameters",                          bool(vulkan11.shaderDrawParameters) },
            { "dynamicRendering",                              bool(vulkan13.dynamicRendering) },
            { "robustImageAccess",                             bool(vulkan13.robustImageAccess) },
            { "synchronization2",                              bool(vulkan13.synchronization2) },
            { "bresenhamLines",                                bool(vulkan14.bresenhamLines) },
            { "maintenance5",                                  bool(vulkan14.maintenance5) },
            { "pushDescriptor",                                bool(vulkan14.pushDescriptor) },
            { "extendedDynamicState",                          bool(dynamicState.extendedDynamicState) },
            { "mutableDescriptorType",                         bool(mutableType.mutableDescriptorType) },
            { "deviceGeneratedCommands",                       bool(generatedCommands.deviceGeneratedCommands) },
            { "descriptorBindingPartiallyBound",               bool(vulkan12.descriptorBindingPartiallyBound) },
            { "descriptorBindingSampledImageUpdateAfterBind",  bool(vulkan12.descriptorBindingSampledImageUpdateAfterBind) },
            { "descriptorBindingStorageBufferUpdateAfterBind", bool(vulkan12.descriptorBindingStorageBufferUpdateAfterBind) },
            { "descriptorBindingStorageImageUpdateAfterBind",  bool(vulkan12.descriptorBindingStorageImageUpdateAfterBind) },
            { "descriptorBindingVariableDescriptorCount",      bool(vulkan12.descriptorBindingVariableDescriptorCount) },
            { "runtimeDescriptorArray",                        bool(vulkan12.runtimeDescriptorArray) },
            { "timelineSemaphore",                             bool(vulkan12.timelineSemaphore) },
            { "bufferDeviceAddress",                           bool(vulkan12.bufferDeviceAddress) },
            { "pipelineStatisticsQuery",                       bool(core.pipelineStatisticsQuery) },
            { "geometryShader",                                bool(core.geometryShader) },
            { "samplerAnisotropy",                             bool(core.samplerAnisotropy) },
            { "shaderStorageImageReadWithoutFormat",           bool(core.shaderStorageImageReadWithoutFormat) },
            { "shaderStorageImageWriteWithoutFormat",          bool(core.shaderStorageImageWriteWithoutFormat) },
            { "scalarBlockLayout",                             bool(vulkan12.scalarBlockLayout) },
            { "shaderDemoteToHelperInvocation",                bool(vulkan13.shaderDemoteToHelperInvocation) },
        }};

        bool supportsRequiredFeatures = true;
        for (const auto& [name, supported] : required)
        {
            if (!supported)
            {
                LOG_WARNING("Device '{}' is missing required feature: {}", physicalDevice.getProperties().deviceName.data(), name);
                supportsRequiredFeatures = false;
            }
        }

        return supportsRequiredFeatures;
    }
} // namespace rhi::vulkan
