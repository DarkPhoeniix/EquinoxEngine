
#include "RHI_PCH.h"

#include "VulkanPipelineState.h"

#include "VulkanDescriptorHeap.h"
#include "VulkanDevice.h"
#include "VulkanHelpers.h"

#include "PipelineHelpers.h"

#include <json/json.h>

#include <filesystem>
#include <fstream>

namespace rhi::vulkan
{
    namespace
    {
        static const std::string kShaderNameExtension = ".spv";

        static std::vector<char> ReadFile(const std::string& filename)
        {
            std::ifstream file(filename, std::ios::ate | std::ios::binary);
            if (!file.is_open())
            {
                throw std::runtime_error("failed to open file!");
            }
            std::vector<char> buffer(file.tellg());
            file.seekg(0, std::ios::beg);
            file.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
            file.close();
            return buffer;
        }

        // TODO: add FORMAT types
        const std::map<std::string, vk::Format> TEX_FORMAT =
        {
            { "R8G8B8A8_UNORM",        vk::Format::eR8G8B8A8Unorm         },
            { "R8G8B8A8_SNORM",        vk::Format::eR8G8B8A8Snorm         },
            { "R32G32B32A32_FLOAT",    vk::Format::eR32G32B32A32Sfloat    },
            { "R11G11B10_FLOAT",       vk::Format::eB10G11R11UfloatPack32 },
            { "D32_FLOAT",             vk::Format::eD32Sfloat             },
            { "R32_FLOAT",             vk::Format::eR32Sfloat             },
        };

        vk::Format ParseTexFormat(const std::string& str)
        {
            auto it = TEX_FORMAT.find(str);
            if (it != TEX_FORMAT.end())
            {
                return it->second;
            }

            LOG_WARNING("Failed to parse {} from the texture format description", str);
            return TEX_FORMAT.begin()->second;
        }

        vk::PrimitiveTopology ParseTopologyType(const std::string& typeName)
        {
            if (typeName == "point")    return vk::PrimitiveTopology::ePointList;
            if (typeName == "line")     return vk::PrimitiveTopology::eLineList;
            if (typeName == "triangle") return vk::PrimitiveTopology::eTriangleList;

            LOG_WARNING("Failed to parse {} from topology type description", typeName);
            return vk::PrimitiveTopology::eTriangleList;
        }

        struct VertexInputData
        {
            std::vector<vk::VertexInputBindingDescription>   bindings;
            std::vector<vk::VertexInputAttributeDescription> attributes;
        };

        VertexInputData ParseVertexInputData(const Json::Value& layout)
        {
            VertexInputData result;
            if (layout.isNull())
            {
                return result;
            }

            std::map<std::uint32_t, std::uint32_t> slotStride;

            for (std::uint32_t i = 0; i < layout.size(); ++i)
            {
                const Json::Value&  elem      = layout[i];
                const std::uint32_t slot      = elem["Slot"].asUInt();
                const std::uint32_t offset    = elem["Offset"].asUInt();
                const rhi::Format   rhiFormat = internal::ParseFormat(elem["Format"].asCString());

                result.attributes.push_back(
                {
                    .location = i,
                    .binding  = slot,
                    .format   = GetVkVertexFormat(rhiFormat),
                    .offset   = offset
                });

                // Only a placeholder: the stride is dynamic state, set from the vertex buffer view at bind time
                slotStride[slot] = std::max(slotStride[slot], offset + GetVkFormatSize(rhiFormat));
            }

            for (const auto& [slot, stride] : slotStride)
            {
                result.bindings.push_back(
                {
                    .binding   = slot,
                    .stride    = stride,
                    .inputRate = vk::VertexInputRate::eVertex
                });
            }

            return result;
        }

        std::vector<vk::DescriptorSetLayout> CreateDescriptorSetLayouts(vk::Device device)
        {
            // Set 0: frame constants (b0)
            const vk::DescriptorSetLayoutBinding set0Binding =
            {
                .binding         = 0,
                .descriptorType  = vk::DescriptorType::eUniformBuffer,
                .descriptorCount = 1,
                .stageFlags      = vk::ShaderStageFlagBits::eAll
            };

            // A push descriptor set, so SetGraphicsCBV/SetComputeCBV can write b0 straight into the command buffer
            const vk::DescriptorSetLayoutCreateInfo set0CreateInfo =
            {
                .flags        = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptor,
                .bindingCount = 1,
                .pBindings    = &set0Binding
            };

            auto [set0Result, set0Layout] = device.createDescriptorSetLayout(set0CreateInfo);
            VK_CHECK(set0Result, "Failed to create descriptor set layout (set 0)");

            // Set 1: bindless resource heap — ResourceDescriptorHeap equivalent. DXC aliases all the
            // resource types at binding 0, which only the mutable binding of the heap's layout allows
            return { set0Layout, VulkanDescriptorHeap::CreateSetLayout(device) };
        }

        vk::PipelineLayout CreatePipelineLayout(const VulkanDevice* device, const std::vector<vk::DescriptorSetLayout>& ownedSetLayouts)
        {
            // Set 2: static samplers (s0..s12), shared by all pipelines and owned by the device
            std::vector<vk::DescriptorSetLayout> setLayouts = ownedSetLayouts;
            ASSERT(setLayouts.size() == STATIC_SAMPLER_SET, "The static sampler set must follow the sets owned by the pipeline.");
            setLayouts.push_back(device->GetStaticSamplerSetLayout());

            const vk::PushConstantRange pushConstantRange =
            {
                .stageFlags = vk::ShaderStageFlagBits::eAll,
                .offset     = 0,
                .size       = ROOT_CONSTANT_COUNT * sizeof(std::uint32_t)
            };

            const vk::PipelineLayoutCreateInfo createInfo =
            {
                .setLayoutCount         = static_cast<std::uint32_t>(setLayouts.size()),
                .pSetLayouts            = setLayouts.data(),
                .pushConstantRangeCount = 1,
                .pPushConstantRanges    = &pushConstantRange
            };

            auto [result, pipelineLayout] = VulkanCast<vk::Device>(device->GetNative()).createPipelineLayout(createInfo);
            VK_CHECK(result, "Failed to create pipeline layout");

            return pipelineLayout;
        }
    } // namespace unnamed

    VulkanPipelineState::VulkanPipelineState(rhi::Device* device, const std::string& filepath)
        : _pipelineLayout(nullptr)
        , _pipeline(nullptr)
        , _type(rhi::PipelineStateType::Graphics)
        , _device(device)
    {
        Parse(filepath);
    }

    VulkanPipelineState::VulkanPipelineState(VulkanPipelineState&& other) noexcept
        : _pipelineLayout(std::exchange(other._pipelineLayout, nullptr))
        , _pipeline(std::exchange(other._pipeline, nullptr))
        , _descriptorSetLayouts(std::move(other._descriptorSetLayouts))
        , _type(other._type)
        , _device(other._device)
#if ENABLE_DEBUG_NAMES
        , _name(std::move(other._name))
#endif // ENABLE_DEBUG_NAMES
    {
    }

    VulkanPipelineState::~VulkanPipelineState()
    {
        if (_pipeline || _pipelineLayout || !_descriptorSetLayouts.empty())
        {
            vk::Device vkDevice = VulkanCast<vk::Device>(_device->GetNative());
            if (_pipeline)
            {
                vkDevice.destroyPipeline(_pipeline);
            }
            if (_pipelineLayout)
            {
                vkDevice.destroyPipelineLayout(_pipelineLayout);
            }
            for (vk::DescriptorSetLayout layout : _descriptorSetLayouts)
            {
                vkDevice.destroyDescriptorSetLayout(layout);
            }
        }
    }

    VulkanPipelineState& VulkanPipelineState::operator=(VulkanPipelineState&& other) noexcept
    {
        if (this != &other)
        {
            _pipelineLayout      = std::exchange(other._pipelineLayout, nullptr);
            _pipeline            = std::exchange(other._pipeline, nullptr);
            _descriptorSetLayouts = std::move(other._descriptorSetLayouts);
            _type                = other._type;
            _device              = other._device;
#if ENABLE_DEBUG_NAMES
            _name = std::move(other._name);
#endif // ENABLE_DEBUG_NAMES
        }
        return *this;
    }

    vk::Pipeline VulkanPipelineState::GetPipeline() const
    {
        return _pipeline;
    }

    vk::PipelineLayout VulkanPipelineState::GetPipelineLayout() const
    {
        return _pipelineLayout;
    }

    rhi::PipelineStateType VulkanPipelineState::GetType() const
    {
        return _type;
    }

    void* VulkanPipelineState::GetNative() const
    {
        return VulkanNative(_pipeline);
    }

    void* VulkanPipelineState::GetNativeRootSignature() const
    {
        return VulkanNative(_pipelineLayout);
    }

    void VulkanPipelineState::Parse(const std::string& filepath)
    {
        // TODO: move to rhi::PipelineState?

        Json::Value jsonRoot = internal::ParseJson(filepath);
        ASSERT(!jsonRoot.isNull() || jsonRoot.empty(), "Failed to parse JSON from file: " + filepath);

        std::string pipelineType = jsonRoot["PipelineType"].asCString();
        _type = internal::ParsePipelineType(pipelineType);

        switch (_type)
        {
        case PipelineStateType::Graphics:
            ParseGraphicsPipeline(jsonRoot);
            break;
        case PipelineStateType::Compute:
            ParseComputePipeline(jsonRoot);
            break;
        default:
            UNREACHABLE("Unsupported pipeline state type!");
            return;
        }
    }

    void VulkanPipelineState::ParseGraphicsPipeline(const Json::Value& fileRoot)
    {
        vk::Device nativeDevice = VulkanCast<vk::Device>(_device->GetNative());

        std::vector<vk::PipelineShaderStageCreateInfo> shaderStages = LoadShaderStages(fileRoot);

        const RasterizerState   rasterizerState   = ParseRasterizerDescription(fileRoot["Raster"].asCString());
        const DepthStencilState depthStencilState = ParseDepthStencilDescription(fileRoot["Depth"].asCString());
        const BlendState        blendState        = ParseBlendDescription(fileRoot["Blend"].asCString());

        // D3D12 draws aliased lines with the diamond-exit rule, which is the Bresenham mode in Vulkan
        const vk::PipelineRasterizationLineStateCreateInfo lineInfo =
        {
            .lineRasterizationMode = vk::LineRasterizationMode::eBresenham
        };
        vk::PipelineRasterizationStateCreateInfo rasterizationInfo = GetVkRasterizationDesc(rasterizerState);
        rasterizationInfo.pNext = &lineInfo;

        const vk::PipelineMultisampleStateCreateInfo   multisampleInfo   = GetVkMultisampleDesc(rasterizerState);
        const vk::PipelineDepthStencilStateCreateInfo  depthStencilInfo  = GetVkDepthStencilDescription(depthStencilState);

        const std::uint32_t rtCount = fileRoot["RenderTargets"].size();
        std::vector<vk::PipelineColorBlendAttachmentState> colorBlendAttachments;
        for (std::uint32_t i = 0; i < rtCount; ++i)
        {
            colorBlendAttachments.push_back(GetVkColorBlendAttachmentDesc(blendState.RenderTargets[i]));
        }

        vk::PipelineColorBlendStateCreateInfo colorBlendInfo = GetVkColorBlendDesc(blendState);
        colorBlendInfo.attachmentCount = rtCount;
        colorBlendInfo.pAttachments    = colorBlendAttachments.data();

        auto [vertexBindings, vertexAttributes] = ParseVertexInputData(fileRoot["Layout"]);
        const vk::PipelineVertexInputStateCreateInfo vertexInputInfo =
        {
            .vertexBindingDescriptionCount   = static_cast<std::uint32_t>(vertexBindings.size()),
            .pVertexBindingDescriptions      = vertexBindings.data(),
            .vertexAttributeDescriptionCount = static_cast<std::uint32_t>(vertexAttributes.size()),
            .pVertexAttributeDescriptions    = vertexAttributes.data()
        };

        const vk::PipelineInputAssemblyStateCreateInfo inputAssemblyInfo = GetVkInputAssemblyDesc(ParseTopologyType(fileRoot["TopologyType"].asCString()));
        const vk::PipelineViewportStateCreateInfo      viewportInfo      = GetVkViewportDesc();

        const bool hasTessellation = !fileRoot["HS"].isNull() || !fileRoot["DS"].isNull();
        const vk::PipelineTessellationStateCreateInfo tessellationInfo = {};

        std::vector<vk::DynamicState> dynamicStates =
        {
            vk::DynamicState::eViewport,
            vk::DynamicState::eScissor,
            vk::DynamicState::ePrimitiveTopology
        };
        if (!vertexBindings.empty())
        {
            // Pipelines without vertex buffers never bind any, which would leave the stride unset
            dynamicStates.push_back(vk::DynamicState::eVertexInputBindingStride);
        }
        const vk::PipelineDynamicStateCreateInfo dynamicStateInfo =
        {
            .dynamicStateCount = static_cast<std::uint32_t>(dynamicStates.size()),
            .pDynamicStates    = dynamicStates.data()
        };

        // TODO: root signature is unified and identical across all pipelines — descriptor set layouts
        // should be owned by VulkanDevice and shared, same fix needed for D3D12 root signature duplication
        _descriptorSetLayouts = CreateDescriptorSetLayouts(nativeDevice);
        const vk::PipelineLayout pipelineLayout = CreatePipelineLayout(static_cast<const VulkanDevice*>(_device), _descriptorSetLayouts);

        std::vector<vk::Format> colorAttachmentFormats;
        for (const auto& rt : fileRoot["RenderTargets"])
        {
            colorAttachmentFormats.push_back(ParseTexFormat(rt.asCString()));
        }

        const vk::Format depthFormat = fileRoot["DepthBuffer"].isNull()
            ? vk::Format::eUndefined
            : vk::Format::eD32Sfloat;

        const vk::PipelineRenderingCreateInfo renderingInfo =
        {
            .colorAttachmentCount    = static_cast<std::uint32_t>(colorAttachmentFormats.size()),
            .pColorAttachmentFormats = colorAttachmentFormats.data(),
            .depthAttachmentFormat   = depthFormat,
            .stencilAttachmentFormat = vk::Format::eUndefined
        };

        // Create the graphics pipeline
        vk::GraphicsPipelineCreateInfo pipelineCreateInfo =
        {
            .pNext               = &renderingInfo,
            .flags               = {},
            .stageCount          = static_cast<std::uint32_t>(shaderStages.size()),
            .pStages             = shaderStages.data(),
            .pVertexInputState   = &vertexInputInfo,
            .pInputAssemblyState = &inputAssemblyInfo,
            .pTessellationState  = hasTessellation ? &tessellationInfo : nullptr,
            .pViewportState      = &viewportInfo,
            .pRasterizationState = &rasterizationInfo,
            .pMultisampleState   = &multisampleInfo,
            .pDepthStencilState  = &depthStencilInfo,
            .pColorBlendState    = &colorBlendInfo,
            .pDynamicState       = &dynamicStateInfo,
            .layout              = pipelineLayout,
            .renderPass          = nullptr,
            .subpass             = 0,
            .basePipelineHandle  = {},
            .basePipelineIndex   = -1
        };

        // Create the pipeline cache
        vk::PipelineCacheCreateInfo cacheCreateInfo =
        {
            .flags = {},
            .initialDataSize = {},
            .pInitialData = {}
        };

        auto [cacheCreateResult, pipelineCache] = nativeDevice.createPipelineCache(cacheCreateInfo);
        VK_CHECK(cacheCreateResult, "Failed to create pipeline cache");

        auto [pipelineCreateResult, pipeline] = nativeDevice.createGraphicsPipeline(pipelineCache, pipelineCreateInfo);
        VK_CHECK(pipelineCreateResult, "Failed to create graphics pipeline");

        nativeDevice.destroyPipelineCache(pipelineCache);
        for (auto& stage : shaderStages)
        {
            nativeDevice.destroyShaderModule(stage.module);
        }

        _pipelineLayout = pipelineLayout;
        _pipeline       = pipeline;
    }

    void VulkanPipelineState::ParseComputePipeline(const Json::Value& fileRoot)
    {
        vk::Device nativeDevice = VulkanCast<vk::Device>(_device->GetNative());

        vk::PipelineShaderStageCreateInfo stageInfo = LoadShaderStage(fileRoot["CS"].asString(), vk::ShaderStageFlagBits::eCompute);

        _descriptorSetLayouts = CreateDescriptorSetLayouts(nativeDevice);
        const vk::PipelineLayout pipelineLayout = CreatePipelineLayout(static_cast<const VulkanDevice*>(_device), _descriptorSetLayouts);

        const vk::ComputePipelineCreateInfo pipelineCreateInfo =
        {
            .stage  = stageInfo,
            .layout = pipelineLayout
        };

        auto [pipelineCreateResult, pipeline] = nativeDevice.createComputePipeline(nullptr, pipelineCreateInfo);
        VK_CHECK(pipelineCreateResult, "Failed to create compute pipeline");

        nativeDevice.destroyShaderModule(stageInfo.module);

        _pipelineLayout = pipelineLayout;
        _pipeline       = pipeline;
    }

    rhi::BlendState VulkanPipelineState::ParseBlendDescription(const std::string& filepath)
    {
        // TODO: duplicates D3D12PipelineState::ParseBlendDescription
        Json::Value root = internal::ParseJson(filepath);
        ASSERT(!root.isNull() || root.empty(), "Failed to parse JSON from file: " + filepath);

        BlendState description = {};

        int renderTargetsSize = root["RenderTargets"].size();
        for (int i = 0; i < renderTargetsSize; ++i)
        {
            Json::Value target = root["RenderTargets"][i];
            description.RenderTargets[i].BlendEnable = target["BlendEnable"].asBool();
            description.RenderTargets[i].SrcBlend = internal::ParseBlend(target["SrcBlend"].asCString());
            description.RenderTargets[i].DestBlend = internal::ParseBlend(target["DestBlend"].asCString());
            description.RenderTargets[i].BlendOp = internal::ParseBlendOp(target["BlendOp"].asCString());

            description.RenderTargets[i].SrcBlendAlpha = internal::ParseBlend(target["SrcBlendAlpha"].asCString());
            description.RenderTargets[i].DestBlendAlpha = internal::ParseBlend(target["DestBlendAlpha"].asCString());
            description.RenderTargets[i].BlendOpAlpha = internal::ParseBlendOp(target["BlendOpAlpha"].asCString());

            description.RenderTargets[i].RenderTargetWriteMask = internal::ParseColorWriteEnable(target["RenderTargetWriteMask"].asCString());

            description.RenderTargets[i].LogicOpEnable = target["LogicOpEnable"].asBool();
            description.RenderTargets[i].LogicOp = internal::ParseLogicOp(target["LogicOp"].asCString());
        }

        return description;
    }

    rhi::RasterizerState VulkanPipelineState::ParseRasterizerDescription(const std::string& filepath)
    {
        // TODO: duplicates D3D12PipelineState::ParseRasterizerDescription
        Json::Value root = internal::ParseJson(filepath);
        ASSERT(!root.isNull() || root.empty(), "Failed to parse JSON from file: " + filepath);

        RasterizerState description = {};
        description.FillMode = internal::ParseFillMode(root["FillMode"].asCString());
        description.CullMode = internal::ParseCullMode(root["CullMode"].asCString());
        description.DepthClipEnable = root["DepthClipEnable"].asBool();

        return description;
    }

    rhi::DepthStencilState VulkanPipelineState::ParseDepthStencilDescription(const std::string& filepath)
    {
        // TODO: duplicates D3D12PipelineState::ParseDepthStencilDescription
        Json::Value root = internal::ParseJson(filepath);
        ASSERT(!root.isNull() || root.empty(), "Failed to parse JSON from file: " + filepath);

        DepthStencilState description = {};
        description.DepthEnable = root["DepthEnable"].asBool();
        description.DepthFunc = internal::ParseComparisonFunc(root["DepthFunc"].asCString());
        description.DepthWriteMask = internal::ParseDepthWriteMask(root["DepthWriteMask"].asCString());
        description.StencilEnable = root["StencilEnable"].asBool();

        return description;
    }

    std::vector<vk::PipelineShaderStageCreateInfo> VulkanPipelineState::LoadShaderStages(const Json::Value& fileRoot)
    {
        std::vector<vk::PipelineShaderStageCreateInfo> shaderStages;

        if (!fileRoot["CS"].isNull())
        {
            shaderStages.push_back(LoadShaderStage(fileRoot["CS"].asString(), vk::ShaderStageFlagBits::eCompute));
        }

        if (!fileRoot["VS"].isNull())
        {
            shaderStages.push_back(LoadShaderStage(fileRoot["VS"].asString(), vk::ShaderStageFlagBits::eVertex));
        }

        if (!fileRoot["GS"].isNull())
        {
            shaderStages.push_back(LoadShaderStage(fileRoot["GS"].asString(), vk::ShaderStageFlagBits::eGeometry));
        }

        if (!fileRoot["HS"].isNull())
        {
            shaderStages.push_back(LoadShaderStage(fileRoot["HS"].asString(), vk::ShaderStageFlagBits::eTessellationControl));
        }

        if (!fileRoot["DS"].isNull())
        {
            shaderStages.push_back(LoadShaderStage(fileRoot["DS"].asString(), vk::ShaderStageFlagBits::eTessellationEvaluation));
        }

        if (!fileRoot["PS"].isNull())
        {
            shaderStages.push_back(LoadShaderStage(fileRoot["PS"].asString(), vk::ShaderStageFlagBits::eFragment));
        }

        return shaderStages;
    }

    vk::PipelineShaderStageCreateInfo VulkanPipelineState::LoadShaderStage(const std::string& fileName, vk::ShaderStageFlagBits stage)
    {
        std::string psPath = fileName + kShaderNameExtension;
        vk::ShaderModule psModule = LoadShaderModule(psPath);
        vk::PipelineShaderStageCreateInfo psStageInfo =
        {
            .stage = stage,
            .module = psModule,
            .pName = "main"
        };

        return psStageInfo;
    }

    vk::ShaderModule VulkanPipelineState::LoadShaderModule(const std::string& filepath)
    {
        vk::Device nativeDevice = VulkanCast<vk::Device>(_device->GetNative());

        const std::vector<char> shaderCode = ReadFile(filepath);
        vk::ShaderModuleCreateInfo shaderModuleCreateInfo = 
        {
            .flags = {},
            .codeSize = shaderCode.size() * sizeof(char),
            .pCode = reinterpret_cast<const uint32_t*>(shaderCode.data())
        };

        auto [createResult, shaderModule] = nativeDevice.createShaderModule(shaderModuleCreateInfo);
        VK_CHECK(createResult, "Failed to create shader module");

        return shaderModule;
    }

} // namespace rhi::vulkan
