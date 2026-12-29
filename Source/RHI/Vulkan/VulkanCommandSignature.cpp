#include "RHI_PCH.h"

#include "VulkanCommandSignature.h"

#include "VulkanDevice.h"
#include "VulkanHelpers.h"

namespace rhi::vulkan
{
    namespace
    {
        // The argument buffers are written with the D3D12 structures. The Vulkan ones have the same members
        std::uint32_t GetArgumentSize(const IndirectArgumentDescription& argument)
        {
            switch (argument.Type)
            {
            case IndirectArgumentType::Draw:                  return sizeof(vk::DrawIndirectCommand);
            case IndirectArgumentType::DrawIndexed:           return sizeof(vk::DrawIndexedIndirectCommand);
            case IndirectArgumentType::Dispatch:              return sizeof(vk::DispatchIndirectCommand);
            case IndirectArgumentType::VertexBufferView:      return sizeof(vk::BindVertexBufferIndirectCommandEXT);
            case IndirectArgumentType::IndexBufferView:       return sizeof(vk::BindIndexBufferIndirectCommandEXT);
            case IndirectArgumentType::Constant:              return sizeof(std::uint32_t) * argument.Constant.Num32BitValuesToSet;
            case IndirectArgumentType::ConstantBufferView:
            case IndirectArgumentType::ShaderResourceView:
            case IndirectArgumentType::UnorderedResourceView: return sizeof(vk::DeviceAddress);
            default:
                UNREACHABLE("Unsupported indirect argument type.");
                return 0;
            }
        }
    } // namespace unnamed

    VulkanCommandSignature::VulkanCommandSignature(VulkanDevice* device, const std::vector<IndirectArgumentDescription>& arguments, PipelineState* pipelineState, const std::string& name)
        : _stride(0)
        , _layout(nullptr)
        , _device(device)
    {
        for (const IndirectArgumentDescription& argument : arguments)
        {
            _stride += GetArgumentSize(argument);
        }
        // The D3D12 backend aligns the stride to 16 bytes, and both read the same buffers
        _stride = Math::AlignUp(_stride, 16);

        const bool isLoneDispatch = arguments.size() == 1 && arguments.front().Type == IndirectArgumentType::Dispatch;
        if (!isLoneDispatch)
        {
            CreateIndirectCommandsLayout(arguments, pipelineState, name);
        }
    }

    VulkanCommandSignature::~VulkanCommandSignature()
    {
        if (_layout)
        {
            VulkanCast<vk::Device>(_device->GetNative()).destroyIndirectCommandsLayoutEXT(_layout);
        }
    }

    std::uint32_t VulkanCommandSignature::GetStride() const
    {
        return _stride;
    }

    vk::IndirectCommandsLayoutEXT VulkanCommandSignature::GetIndirectCommandsLayout() const
    {
        return _layout;
    }

    void* VulkanCommandSignature::GetNative() const
    {
        return VulkanNative(_layout);
    }

    void VulkanCommandSignature::CreateIndirectCommandsLayout(const std::vector<IndirectArgumentDescription>& arguments, PipelineState* pipelineState, const std::string& name)
    {
        ASSERT(pipelineState, "Commands that change root arguments need a pipeline state for its root signature.");

        // The tokens point to these, so they must not be reallocated
        std::vector<vk::IndirectCommandsVertexBufferTokenEXT> vertexBufferTokens(arguments.size());
        std::vector<vk::IndirectCommandsPushConstantTokenEXT> pushConstantTokens(arguments.size());
        // D3D12 index buffer views hold DXGI formats, which this mode reads directly
        const vk::IndirectCommandsIndexBufferTokenEXT indexBufferToken = { .mode = vk::IndirectCommandsInputModeFlagBitsEXT::eDxgiIndexBuffer };

        std::vector<vk::IndirectCommandsLayoutTokenEXT> tokens;
        std::uint32_t offset = 0;

        for (std::size_t i = 0; i < arguments.size(); ++i)
        {
            const IndirectArgumentDescription& argument = arguments[i];

            switch (argument.Type)
            {
            case IndirectArgumentType::VertexBufferView:
                vertexBufferTokens[i] = { .vertexBindingUnit = argument.VertexBuffer.Slot };
                tokens.push_back({ .type = vk::IndirectCommandsTokenTypeEXT::eVertexBuffer, .data = { .pVertexBuffer = &vertexBufferTokens[i] }, .offset = offset });
                break;
            case IndirectArgumentType::IndexBufferView:
                tokens.push_back({ .type = vk::IndirectCommandsTokenTypeEXT::eIndexBuffer, .data = { .pIndexBuffer = &indexBufferToken }, .offset = offset });
                break;
            case IndirectArgumentType::Constant:
                ASSERT(argument.Constant.RootParameterIndex == 1, "Only the root constants at root parameter 1 are supported.");
                pushConstantTokens[i] =
                {
                    .updateRange =
                    {
                        .stageFlags = vk::ShaderStageFlagBits::eAll,
                        .offset = argument.Constant.DestOffsetIn32BitValues * static_cast<std::uint32_t>(sizeof(std::uint32_t)),
                        .size = argument.Constant.Num32BitValuesToSet * static_cast<std::uint32_t>(sizeof(std::uint32_t))
                    }
                };
                tokens.push_back({ .type = vk::IndirectCommandsTokenTypeEXT::ePushConstant, .data = { .pPushConstant = &pushConstantTokens[i] }, .offset = offset });
                break;
            case IndirectArgumentType::ConstantBufferView:
                // Generated commands can't rebind descriptors, so this argument is skipped: the CBV has to be set before ExecuteIndirect
                break;
            case IndirectArgumentType::Draw:
                tokens.push_back({ .type = vk::IndirectCommandsTokenTypeEXT::eDraw, .offset = offset });
                break;
            case IndirectArgumentType::DrawIndexed:
                tokens.push_back({ .type = vk::IndirectCommandsTokenTypeEXT::eDrawIndexed, .offset = offset });
                break;
            default:
                // TODO: dispatches that change bindings, and root SRVs/UAVs, which the root signature doesn't have
                NOT_IMPLEMENTED();
                break;
            }

            offset += GetArgumentSize(argument);
        }

        const vk::IndirectCommandsLayoutCreateInfoEXT createInfo =
        {
            .shaderStages = vk::ShaderStageFlagBits::eAllGraphics,
            .indirectStride = _stride,
            .pipelineLayout = VulkanCast<vk::PipelineLayout>(pipelineState->GetNativeRootSignature()),
            .tokenCount = static_cast<std::uint32_t>(tokens.size()),
            .pTokens = tokens.data()
        };

        vk::Device logicalDevice = VulkanCast<vk::Device>(_device->GetNative());

        auto [result, layout] = logicalDevice.createIndirectCommandsLayoutEXT(createInfo);
        VK_CHECK(result, "Failed to create indirect commands layout");
        _layout = layout;

        SetVulkanName(logicalDevice, _layout, name);
    }
} // namespace rhi::vulkan
