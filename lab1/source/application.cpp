#include "application.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

#include <fstream>
#include <iostream>
#include <vector>

#include <imgui.h>

namespace application {

namespace {

constexpr float pi = 3.14159265358979323846f;


struct Mat4 {
	float m[4][4];
};

Mat4 identity() {
	Mat4 r{};
	r.m[0][0] = r.m[1][1] = r.m[2][2] = r.m[3][3] = 1.0f;
	return r;
}

Mat4 operator*(const Mat4& a, const Mat4& b) {
	Mat4 r{};
	for (int c = 0; c < 4; ++c) {
		for (int row = 0; row < 4; ++row) {
			float sum = 0.0f;
			for (int k = 0; k < 4; ++k) {
				sum += a.m[k][row] * b.m[c][k];
			}
			r.m[c][row] = sum;
		}
	}
	return r;
}

Mat4 translation(float x, float y, float z) {
	Mat4 r = identity();
	r.m[3][0] = x;
	r.m[3][1] = y;
	r.m[3][2] = z;
	return r;
}

Mat4 rotationX(float angle) {
	const float c = std::cos(angle), s = std::sin(angle);
	Mat4 r = identity();
	r.m[1][1] = c;  r.m[2][1] = -s;
	r.m[1][2] = s;  r.m[2][2] = c;
	return r;
}

Mat4 rotationY(float angle) {
	const float c = std::cos(angle), s = std::sin(angle);
	Mat4 r = identity();
	r.m[0][0] = c;  r.m[2][0] = s;
	r.m[0][2] = -s; r.m[2][2] = c;
	return r;
}

Mat4 perspective(float fov_y, float aspect, float z_near, float z_far) {
	const float f = 1.0f / std::tan(fov_y * 0.5f);
	Mat4 r{};
	r.m[0][0] = f / aspect;
	r.m[1][1] = -f;
	r.m[2][2] = z_far / (z_near - z_far);
	r.m[2][3] = -1.0f;
	r.m[3][2] = (z_near * z_far) / (z_near - z_far);
	return r;
}

struct PushConstants {
	Mat4 mvp;
	Mat4 mv;
};

static_assert(sizeof(PushConstants) == 128, "Push constants must be 128 bytes");


struct Vertex {
	float position[3];
};

constexpr uint32_t sphere_segments = 12;
constexpr uint32_t sphere_rings = 9;

void generateSphere(std::vector<Vertex>& vertices, std::vector<uint16_t>& indices) {
	vertices.clear();
	indices.clear();

	vertices.push_back({ { 0.0f, 1.0f, 0.0f } });

	for (uint32_t r = 1; r < sphere_rings; ++r) {
		const float theta = pi * float(r) / float(sphere_rings);
		const float y = std::cos(theta);
		const float radius = std::sin(theta);

		for (uint32_t s = 0; s < sphere_segments; ++s) {
			const float phi = 2.0f * pi * float(s) / float(sphere_segments);
			vertices.push_back({ { radius * std::cos(phi), y, radius * std::sin(phi) } });
		}
	}

	vertices.push_back({ { 0.0f, -1.0f, 0.0f } });

	const auto ring_vertex = [](uint32_t ring, uint32_t segment) -> uint16_t {
		return uint16_t(1 + (ring - 1) * sphere_segments + (segment % sphere_segments));
	};
	const uint16_t north = 0;
	const uint16_t south = uint16_t(vertices.size() - 1);

	for (uint32_t s = 0; s < sphere_segments; ++s) {
		indices.push_back(north);
		indices.push_back(ring_vertex(1, s + 1));
		indices.push_back(ring_vertex(1, s));
	}

	for (uint32_t r = 1; r < sphere_rings - 1; ++r) {
		for (uint32_t s = 0; s < sphere_segments; ++s) {
			const uint16_t a = ring_vertex(r, s);
			const uint16_t b = ring_vertex(r, s + 1);
			const uint16_t c = ring_vertex(r + 1, s);
			const uint16_t d = ring_vertex(r + 1, s + 1);

			indices.insert(indices.end(), { a, b, c });
			indices.insert(indices.end(), { b, d, c });
		}
	}

	for (uint32_t s = 0; s < sphere_segments; ++s) {
		indices.push_back(south);
		indices.push_back(ring_vertex(sphere_rings - 1, s));
		indices.push_back(ring_vertex(sphere_rings - 1, s + 1));
	}
}


VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;

VkBuffer vertex_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_allocation = VK_NULL_HANDLE;
VkBuffer index_buffer = VK_NULL_HANDLE;
VmaAllocation index_allocation = VK_NULL_HANDLE;

uint32_t vertex_count = 0;
uint32_t index_count = 0;

double current_time = 0.0;

bool loadShader(const char* path, VkShaderModule& module) {
	auto& context = graphics::internal::context;

	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) {
		std::cerr << "Failed to open shader file '" << path
		          << "'. Run the app from the project root and build the 'shaders' target\n";
		return false;
	}

	const size_t size = size_t(file.tellg());
	if (size == 0 || size % sizeof(uint32_t) != 0) {
		std::cerr << "Shader file '" << path << "' is not valid SPIR-V\n";
		return false;
	}

	std::vector<uint32_t> code(size / sizeof(uint32_t));
	file.seekg(0);
	file.read(reinterpret_cast<char*>(code.data()), std::streamsize(size));

	const VkShaderModuleCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = size,
		.pCode = code.data(),
	};

	if (vkCreateShaderModule(context.device, &info, nullptr, &module) != VK_SUCCESS) {
		std::cerr << "Failed to create shader module from '" << path << "'\n";
		return false;
	}

	return true;
}

bool createBuffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage,
                  VkBuffer& buffer, VmaAllocation& allocation) {
	auto& context = graphics::internal::context;

	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};

	if (vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info,
	                    &buffer, &allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan buffer\n";
		return false;
	}

	if (vmaCopyMemoryToAllocation(context.allocator, data, allocation, 0, size) != VK_SUCCESS) {
		std::cerr << "Failed to upload data to Vulkan buffer\n";
		return false;
	}

	return true;
}

bool createPipeline() {
	auto& context = graphics::internal::context;

	VkShaderModule vert = VK_NULL_HANDLE;
	VkShaderModule frag = VK_NULL_HANDLE;

	if (!loadShader("shaders/sphere.vert.spv", vert) ||
	    !loadShader("shaders/sphere.frag.spv", frag)) {
		if (vert != VK_NULL_HANDLE) {
			vkDestroyShaderModule(context.device, vert, nullptr);
		}
		return false;
	}

	const VkPushConstantRange push_constant_range = {
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
		.offset = 0,
		.size = sizeof(PushConstants),
	};

	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &push_constant_range,
	};

	bool ok = vkCreatePipelineLayout(context.device, &layout_info, nullptr,
	                                 &pipeline_layout) == VK_SUCCESS;
	if (!ok) {
		std::cerr << "Failed to create Vulkan pipeline layout\n";
	}

	if (ok) {
		const VkPipelineShaderStageCreateInfo stages[] = {
			{
				.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
				.stage = VK_SHADER_STAGE_VERTEX_BIT,
				.module = vert,
				.pName = "main",
			},
			{
				.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
				.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
				.module = frag,
				.pName = "main",
			},
		};

		const VkVertexInputBindingDescription binding = {
			.binding = 0,
			.stride = sizeof(Vertex),
			.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
		};

		const VkVertexInputAttributeDescription attribute = {
			.location = 0,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, position),
		};

		const VkPipelineVertexInputStateCreateInfo vertex_input = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
			.vertexBindingDescriptionCount = 1,
			.pVertexBindingDescriptions = &binding,
			.vertexAttributeDescriptionCount = 1,
			.pVertexAttributeDescriptions = &attribute,
		};

		const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
			.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
		};

		const VkPipelineViewportStateCreateInfo viewport = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
			.viewportCount = 1,
			.scissorCount = 1,
		};

		const VkPipelineRasterizationStateCreateInfo rasterization = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
			.polygonMode = VK_POLYGON_MODE_FILL,
			.cullMode = VK_CULL_MODE_NONE,
			.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
			.lineWidth = 1.0f,
		};

		const VkPipelineMultisampleStateCreateInfo multisample = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
			.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
		};

		const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
			.depthTestEnable = VK_TRUE,
			.depthWriteEnable = VK_TRUE,
			.depthCompareOp = VK_COMPARE_OP_LESS,
		};

		const VkPipelineColorBlendAttachmentState blend_attachment = {
			.blendEnable = VK_FALSE,
			.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
			                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
		};

		const VkPipelineColorBlendStateCreateInfo color_blend = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
			.attachmentCount = 1,
			.pAttachments = &blend_attachment,
		};

		const VkDynamicState dynamic_states[] = {
			VK_DYNAMIC_STATE_VIEWPORT,
			VK_DYNAMIC_STATE_SCISSOR,
		};

		const VkPipelineDynamicStateCreateInfo dynamic = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
			.dynamicStateCount = sizeof(dynamic_states) / sizeof(dynamic_states[0]),
			.pDynamicStates = dynamic_states,
		};

		const VkGraphicsPipelineCreateInfo pipeline_info = {
			.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
			.stageCount = sizeof(stages) / sizeof(stages[0]),
			.pStages = stages,
			.pVertexInputState = &vertex_input,
			.pInputAssemblyState = &input_assembly,
			.pViewportState = &viewport,
			.pRasterizationState = &rasterization,
			.pMultisampleState = &multisample,
			.pDepthStencilState = &depth_stencil,
			.pColorBlendState = &color_blend,
			.pDynamicState = &dynamic,
			.layout = pipeline_layout,
			.renderPass = context.render_pass,
			.subpass = 0,
		};

		ok = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info,
		                               nullptr, &pipeline) == VK_SUCCESS;
		if (!ok) {
			std::cerr << "Failed to create Vulkan graphics pipeline\n";
		}
	}

	vkDestroyShaderModule(context.device, vert, nullptr);
	vkDestroyShaderModule(context.device, frag, nullptr);

	return ok;
}

void destroyResources() {
	auto& context = graphics::internal::context;

	if (pipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, pipeline, nullptr);
		pipeline = VK_NULL_HANDLE;
	}
	if (pipeline_layout != VK_NULL_HANDLE) {
		vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
		pipeline_layout = VK_NULL_HANDLE;
	}
	if (vertex_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, vertex_buffer, vertex_allocation);
		vertex_buffer = VK_NULL_HANDLE;
	}
	if (index_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, index_buffer, index_allocation);
		index_buffer = VK_NULL_HANDLE;
	}
}

}

bool initialize() {
	std::vector<Vertex> vertices;
	std::vector<uint16_t> indices;
	generateSphere(vertices, indices);

	vertex_count = uint32_t(vertices.size());
	index_count = uint32_t(indices.size());

	if (!createBuffer(vertices.data(), vertices.size() * sizeof(Vertex),
	                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertex_buffer, vertex_allocation) ||
	    !createBuffer(indices.data(), indices.size() * sizeof(uint16_t),
	                  VK_BUFFER_USAGE_INDEX_BUFFER_BIT, index_buffer, index_allocation) ||
	    !createPipeline()) {
		destroyResources();
		return false;
	}

	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);

	destroyResources();
}

void update(double time) {
	current_time = time;

	ImGui::Begin("Sphere");
	ImGui::Text("FPS: %.1f", double(ImGui::GetIO().Framerate));
	ImGui::Text("Vertices: %u", vertex_count);
	ImGui::Text("Triangles: %u", index_count / 3);
	ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
	if (fd.command_buffer == VK_NULL_HANDLE) {
		return;
	}

	auto& context = graphics::internal::context;
	const VkCommandBuffer cmd = fd.command_buffer;

	const float angle = float(current_time);
	const float aspect = float(context.swapchain_extent.width) /
	                     float(context.swapchain_extent.height);

	const Mat4 model = rotationX(0.4f) * rotationY(angle * 0.8f);
	const Mat4 view = translation(0.0f, 0.0f, -3.0f);
	const Mat4 projection = perspective(60.0f * pi / 180.0f, aspect, 0.1f, 100.0f);

	PushConstants pc;
	pc.mv = view * model;
	pc.mvp = projection * pc.mv;

	const VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(cmd, &begin);

	VkClearValue clear_values[2] = {};
	clear_values[0].color = { { 0.05f, 0.06f, 0.09f, 1.0f } };
	clear_values[1].depthStencil = { 1.0f, 0 };

	const VkRenderPassBeginInfo render_pass_begin = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .offset = { 0, 0 }, .extent = context.swapchain_extent },
		.clearValueCount = 2,
		.pClearValues = clear_values,
	};
	vkCmdBeginRenderPass(cmd, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);

	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

	const VkViewport viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = float(context.swapchain_extent.width),
		.height = float(context.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	const VkRect2D scissor = { .offset = { 0, 0 }, .extent = context.swapchain_extent };
	vkCmdSetViewport(cmd, 0, 1, &viewport);
	vkCmdSetScissor(cmd, 0, 1, &scissor);

	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer, &offset);
	vkCmdBindIndexBuffer(cmd, index_buffer, 0, VK_INDEX_TYPE_UINT16);

	vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);

	vkCmdDrawIndexed(cmd, index_count, 1, 0, 0, 0);

	vkCmdEndRenderPass(cmd);
	vkEndCommandBuffer(cmd);
}

}
