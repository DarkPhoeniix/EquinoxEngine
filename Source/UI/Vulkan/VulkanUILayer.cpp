
#define WIN32_LEAN_AND_MEAN		// Exclude rarely-used stuff from Windows headers
#include <windows.h>

// Must match the vulkan.hpp configuration in RHI_PCH.h, and come before imgui_impl_vulkan.h so that
// vulkan.h is first included with the Win32 platform enabled
#define VULKAN_HPP_NO_CONSTRUCTORS
#define VULKAN_HPP_NO_EXCEPTIONS
#define VULKAN_HPP_ASSERT_ON_RESULT(...)
#define VK_USE_PLATFORM_WIN32_KHR
#define VULKAN_HPP_DISPATCH_LOADER_DYNAMIC 1
#include <vulkan/vulkan.hpp>

#include "VulkanUILayer.h"

#include "Logger/Logger.h"

#include "RHI/CommandList.h"
#include "RHI/DescriptorHeap.h"
#include "RHI/Device.h"
#include "RHI/SwapChain.h"
#include "RHI/Vulkan/VulkanCommandList.h"
#include "RHI/Vulkan/VulkanCommandQueue.h"
#include "RHI/Vulkan/VulkanDevice.h"

#include <imgui.h>
#include <imgui_impl_vulkan.h>
#include <imgui_impl_win32.h>

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);

namespace ui
{
    namespace
    {
        void CheckVkResult(VkResult result)
        {
            VK_CHECK(static_cast<vk::Result>(result), "ImGui Vulkan backend call failed");
        }
    } // namespace unnamed

    VulkanUILayer::VulkanUILayer(rhi::Device* device, void* windowHandle)
        : _device(device)
    {
        // Setup Dear ImGui context
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;     // Enable Keyboard Controls

        auto* vulkanDevice = static_cast<rhi::vulkan::VulkanDevice*>(_device);
        auto* graphicsQueue = static_cast<rhi::vulkan::VulkanCommandQueue*>(_device->GetGraphicsQueue());

        // ImGui builds its pipeline for dynamic rendering, so the attachment formats must match the
        // targets the GUI pass binds: render_target (R8G8B8A8_UNORM) and depth_target (D32_FLOAT)
        static constexpr VkFormat colorFormat = VK_FORMAT_R8G8B8A8_UNORM;

        // ImGui draws with its own descriptor sets and pipeline layout, not the bindless heap.
        // DescriptorPoolSize > 0 lets the backend create a pool for them
        ImGui_ImplVulkan_InitInfo initInfo =
        {
            .ApiVersion = VK_API_VERSION_1_3,
            .Instance = static_cast<VkInstance>(vulkanDevice->GetVulkanInstance()),
            .PhysicalDevice = static_cast<VkPhysicalDevice>(vulkanDevice->GetPhysicalDevice()),
            .Device = static_cast<VkDevice>(_device->GetNative()),
            .QueueFamily = graphicsQueue->GetQueueFamilyIndex(),
            .Queue = static_cast<VkQueue>(graphicsQueue->GetNative()),
            .MinImageCount = rhi::BACK_BUFFER_COUNT,
            .ImageCount = rhi::BACK_BUFFER_COUNT,
            .MSAASamples = VK_SAMPLE_COUNT_1_BIT,
            .DescriptorPoolSize = IMGUI_IMPL_VULKAN_MINIMUM_IMAGE_SAMPLER_POOL_SIZE + 1,
            .UseDynamicRendering = true,
            .PipelineRenderingCreateInfo =
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                .colorAttachmentCount = 1,
                .pColorAttachmentFormats = &colorFormat,
                .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT
            },
            .CheckVkResultFn = CheckVkResult
        };

        // Setup Platform/Renderer backends
        ImGui_ImplWin32_Init(static_cast<HWND>(windowHandle));
        ImGui_ImplVulkan_Init(&initInfo);

        ImGuiStyle& style = ImGui::GetStyle();

        // light style from Pacôme Danhiez (user itamago) https://github.com/ocornut/imgui/pull/511#issuecomment-175719267
        style.Alpha = 1.0f;
        style.FrameRounding = 3.0f;
        style.Colors[ImGuiCol_Text] = ImVec4(0.00f, 0.00f, 0.00f, 1.00f);
        style.Colors[ImGuiCol_TextDisabled] = ImVec4(0.60f, 0.60f, 0.60f, 1.00f);
        style.Colors[ImGuiCol_WindowBg] = ImVec4(0.94f, 0.94f, 0.94f, 0.94f);
        //style.Colors[ImGuiCol_ChildWindowBg] = ImVec4(0.00f, 0.00f, 0.00f, 0.00f);
        style.Colors[ImGuiCol_PopupBg] = ImVec4(1.00f, 1.00f, 1.00f, 0.94f);
        style.Colors[ImGuiCol_Border] = ImVec4(0.00f, 0.00f, 0.00f, 0.39f);
        style.Colors[ImGuiCol_BorderShadow] = ImVec4(1.00f, 1.00f, 1.00f, 0.10f);
        style.Colors[ImGuiCol_FrameBg] = ImVec4(1.00f, 1.00f, 1.00f, 0.94f);
        style.Colors[ImGuiCol_FrameBgHovered] = ImVec4(0.26f, 0.59f, 0.98f, 0.40f);
        style.Colors[ImGuiCol_FrameBgActive] = ImVec4(0.26f, 0.59f, 0.98f, 0.67f);
        style.Colors[ImGuiCol_TitleBg] = ImVec4(0.96f, 0.96f, 0.96f, 1.00f);
        style.Colors[ImGuiCol_TitleBgCollapsed] = ImVec4(1.00f, 1.00f, 1.00f, 0.51f);
        style.Colors[ImGuiCol_TitleBgActive] = ImVec4(0.82f, 0.82f, 0.82f, 1.00f);
        style.Colors[ImGuiCol_MenuBarBg] = ImVec4(0.86f, 0.86f, 0.86f, 1.00f);
        style.Colors[ImGuiCol_ScrollbarBg] = ImVec4(0.98f, 0.98f, 0.98f, 0.53f);
        style.Colors[ImGuiCol_ScrollbarGrab] = ImVec4(0.69f, 0.69f, 0.69f, 1.00f);
        style.Colors[ImGuiCol_ScrollbarGrabHovered] = ImVec4(0.59f, 0.59f, 0.59f, 1.00f);
        style.Colors[ImGuiCol_ScrollbarGrabActive] = ImVec4(0.49f, 0.49f, 0.49f, 1.00f);
        //style.Colors[ImGuiCol_ComboBg] = ImVec4(0.86f, 0.86f, 0.86f, 0.99f);
        style.Colors[ImGuiCol_CheckMark] = ImVec4(0.26f, 0.59f, 0.98f, 1.00f);
        style.Colors[ImGuiCol_SliderGrab] = ImVec4(0.24f, 0.52f, 0.88f, 1.00f);
        style.Colors[ImGuiCol_SliderGrabActive] = ImVec4(0.26f, 0.59f, 0.98f, 1.00f);
        style.Colors[ImGuiCol_Button] = ImVec4(0.26f, 0.59f, 0.98f, 0.40f);
        style.Colors[ImGuiCol_ButtonHovered] = ImVec4(0.26f, 0.59f, 0.98f, 1.00f);
        style.Colors[ImGuiCol_ButtonActive] = ImVec4(0.06f, 0.53f, 0.98f, 1.00f);
        style.Colors[ImGuiCol_Header] = ImVec4(0.88f, 0.09f, 0.26f, 0.31f);
        style.Colors[ImGuiCol_HeaderHovered] = ImVec4(0.88f, 0.09f, 0.26f, 0.80f);
        style.Colors[ImGuiCol_HeaderActive] = ImVec4(0.88f, 0.09f, 0.26f, 1.00f);
        style.Colors[ImGuiCol_Tab] = ImVec4(0.98f, 0.09f, 0.26f, 0.31f);
        style.Colors[ImGuiCol_TabActive] = ImVec4(0.98f, 0.09f, 0.26f, 0.80f);
        style.Colors[ImGuiCol_TabHovered] = ImVec4(0.98f, 0.09f, 0.26f, 1.00f);
        //style.Colors[ImGuiCol_Column] = ImVec4(0.39f, 0.39f, 0.39f, 1.00f);
        //style.Colors[ImGuiCol_ColumnHovered] = ImVec4(0.26f, 0.59f, 0.98f, 0.78f);
        //style.Colors[ImGuiCol_ColumnActive] = ImVec4(0.26f, 0.59f, 0.98f, 1.00f);
        style.Colors[ImGuiCol_ResizeGrip] = ImVec4(1.00f, 1.00f, 1.00f, 0.50f);
        style.Colors[ImGuiCol_ResizeGripHovered] = ImVec4(0.26f, 0.59f, 0.98f, 0.67f);
        style.Colors[ImGuiCol_ResizeGripActive] = ImVec4(0.26f, 0.59f, 0.98f, 0.95f);
        //style.Colors[ImGuiCol_CloseButton] = ImVec4(0.59f, 0.59f, 0.59f, 0.50f);
        //style.Colors[ImGuiCol_CloseButtonHovered] = ImVec4(0.98f, 0.39f, 0.36f, 1.00f);
        //style.Colors[ImGuiCol_CloseButtonActive] = ImVec4(0.98f, 0.39f, 0.36f, 1.00f);
        style.Colors[ImGuiCol_PlotLines] = ImVec4(0.39f, 0.39f, 0.39f, 1.00f);
        style.Colors[ImGuiCol_PlotLinesHovered] = ImVec4(1.00f, 0.43f, 0.35f, 1.00f);
        style.Colors[ImGuiCol_PlotHistogram] = ImVec4(0.90f, 0.70f, 0.00f, 1.00f);
        style.Colors[ImGuiCol_PlotHistogramHovered] = ImVec4(1.00f, 0.60f, 0.00f, 1.00f);
        style.Colors[ImGuiCol_TextSelectedBg] = ImVec4(0.26f, 0.59f, 0.98f, 0.35f);
        //style.Colors[ImGuiCol_ModalWindowDarkening] = ImVec4(0.20f, 0.20f, 0.20f, 0.35f);

        float alpha_ = 0.7f;
        if (true)
        {
            for (int i = 0; i <= ImGuiCol_COUNT; i++)
            {
                ImVec4& col = style.Colors[i];
                float H, S, V;
                ImGui::ColorConvertRGBtoHSV(col.x, col.y, col.z, H, S, V);

                if (S < 0.1f)
                {
                    V = 1.0f - V;
                }
                ImGui::ColorConvertHSVtoRGB(H, S, V, col.x, col.y, col.z);
                if (col.w < 1.00f)
                {
                    col.w *= alpha_;
                }
            }
        }
        else
        {
            for (int i = 0; i <= ImGuiCol_COUNT; i++)
            {
                ImVec4& col = style.Colors[i];
                if (col.w < 1.00f)
                {
                    col.x *= alpha_;
                    col.y *= alpha_;
                    col.z *= alpha_;
                    col.w *= alpha_;
                }
            }
        }
    }

    VulkanUILayer::~VulkanUILayer()
    {
        // ImGui destroys its buffers and pipeline immediately, and frames in flight may still use them
        const vk::Result waitResult = rhi::vulkan::VulkanCast<vk::Device>(_device->GetNative()).waitIdle();
        VK_CHECK(waitResult, "Failed to wait for the device before shutting down ImGui");

        ImGui_ImplVulkan_Shutdown();
        ImGui_ImplWin32_Shutdown();
        ImGui::DestroyContext();
    }

    void VulkanUILayer::Begin()
    {
        // Start the Dear ImGui frame
        ImGui_ImplVulkan_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::NewFrame();
    }

    void VulkanUILayer::End(rhi::CommandList* commandList)
    {
        ImGui::Render();

        // ImGui records its draws straight into the command buffer, so the rendering instance on the
        // targets the GUI pass set has to be begun here rather than by a command list draw
        static_cast<rhi::vulkan::VulkanCommandList*>(commandList)->BeginRendering();

        vk::CommandBuffer commandBuffer = rhi::vulkan::VulkanCast<vk::CommandBuffer>(commandList->GetNative());
        ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), static_cast<VkCommandBuffer>(commandBuffer));
    }

    void VulkanUILayer::OnWindowEvent(const core::WindowEvent& windowEvent)
    {
        ImGui_ImplWin32_WndProcHandler(static_cast<HWND>(windowEvent.WindowHandle),
            static_cast<UINT>(windowEvent.Message),
            static_cast<WPARAM>(windowEvent.WParam),
            static_cast<LPARAM>(windowEvent.LParam));
    }
} // namespace ui
