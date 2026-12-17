#include "application.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

#include <fstream>
#include <iostream>
#include <vector>

#include <imgui.h>

#if defined(_MSC_VER)
#pragma warning(push, 0)
#elif defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmisleading-indentation"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#endif
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace application {

namespace {

constexpr float pi = 3.14159265358979323846f;

constexpr const char* sphere_texture_path = "textures/mei.jpg";
constexpr const char* floor_texture_path = "textures/floor.png";

constexpr uint32_t shadow_map_size = 2048;
constexpr VkFormat shadow_map_format = VK_FORMAT_D32_SFLOAT;

constexpr float light_distance = 20.0f;


struct Vec3 {
	float x, y, z;
};

Vec3 operator-(Vec3 a, Vec3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
Vec3 operator*(Vec3 a, float s) { return { a.x * s, a.y * s, a.z * s }; }
float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

Vec3 cross(Vec3 a, Vec3 b) {
	return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
}

Vec3 normalize(Vec3 v) {
	const float length = std::sqrt(dot(v, v));
	return { v.x / length, v.y / length, v.z / length };
}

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

Mat4 orthographic(float left, float right, float bottom, float top, float z_near, float z_far) {
	Mat4 r = identity();
	r.m[0][0] = 2.0f / (right - left);
	r.m[1][1] = 2.0f / (top - bottom);
	r.m[2][2] = 1.0f / (z_near - z_far);
	r.m[3][0] = -(right + left) / (right - left);
	r.m[3][1] = -(top + bottom) / (top - bottom);
	r.m[3][2] = z_near / (z_near - z_far);
	return r;
}

Mat4 lookAt(Vec3 eye, Vec3 center, Vec3 up) {
	const Vec3 f = normalize(center - eye);
	const Vec3 s = normalize(cross(f, up));
	const Vec3 u = cross(s, f);

	Mat4 r = identity();
	r.m[0][0] = s.x;  r.m[1][0] = s.y;  r.m[2][0] = s.z;
	r.m[0][1] = u.x;  r.m[1][1] = u.y;  r.m[2][1] = u.z;
	r.m[0][2] = -f.x; r.m[1][2] = -f.y; r.m[2][2] = -f.z;
	r.m[3][0] = -dot(s, eye);
	r.m[3][1] = -dot(u, eye);
	r.m[3][2] = dot(f, eye);
	return r;
}


struct SceneUBO {
	Mat4 view_proj;
	Mat4 light_view_proj;
	float camera_pos[4];
	float light_dir[4];
	float light_color[4];
	float ambient[4];
	float shadow[4];
};

static_assert(sizeof(SceneUBO) == 2 * 64 + 5 * 16, "SceneUBO must match std140 layout");

struct ModelUBO {
	Mat4 model;
	float specular[4];
};

static_assert(sizeof(ModelUBO) == 64 + 16, "ModelUBO must match std140 layout");

enum ObjectIndex : uint32_t {
	object_sphere = 0,
	object_floor = 1,
	object_count = 2,
};


struct Vertex {
	float position[3];
	float normal[3];
	float uv[2];
};

Vertex makeVertex(float x, float y, float z, float u, float v) {
	const float length = std::sqrt(x * x + y * y + z * z);
	return { { x, y, z }, { x / length, y / length, z / length }, { u, v } };
}

constexpr uint32_t sphere_segments = 12;
constexpr uint32_t sphere_rings = 7;

void generateSphere(std::vector<Vertex>& vertices, std::vector<uint16_t>& indices) {
	for (uint32_t r = 0; r <= sphere_rings; ++r) {
		const float v = float(r) / float(sphere_rings);
		const float theta = pi * v;
		const float y = std::cos(theta);
		const float radius = std::sin(theta);
		const bool pole = (r == 0 || r == sphere_rings);

		for (uint32_t s = 0; s <= sphere_segments; ++s) {
			const float phi = 2.0f * pi * float(s) / float(sphere_segments);

			const float segment = pole ? float(s) + 0.5f : float(s);
			const float u = 1.0f - segment / float(sphere_segments);

			vertices.push_back(makeVertex(radius * std::cos(phi), y, radius * std::sin(phi), u, v));
		}
	}

	const uint32_t row = sphere_segments + 1;

	for (uint32_t r = 0; r < sphere_rings; ++r) {
		for (uint32_t s = 0; s < sphere_segments; ++s) {
			const uint16_t a = uint16_t(r * row + s);
			const uint16_t b = uint16_t(a + 1);
			const uint16_t c = uint16_t(a + row);
			const uint16_t d = uint16_t(c + 1);

			if (r == 0) {
				indices.insert(indices.end(), { a, c, d });
			} else if (r == sphere_rings - 1) {
				indices.insert(indices.end(), { a, c, b });
			} else {
				indices.insert(indices.end(), { a, c, b });
				indices.insert(indices.end(), { b, c, d });
			}
		}
	}
}

constexpr float floor_half_size = 6.0f;
constexpr float floor_uv_repeat = 3.0f;
constexpr float floor_height = -1.5f;

void generateFloor(std::vector<Vertex>& vertices, std::vector<uint16_t>& indices) {
	const float h = floor_half_size;
	const float t = floor_uv_repeat;

	vertices.push_back({ { -h, 0.0f, -h }, { 0.0f, 1.0f, 0.0f }, { 0.0f, 0.0f } });
	vertices.push_back({ {  h, 0.0f, -h }, { 0.0f, 1.0f, 0.0f }, { t,    0.0f } });
	vertices.push_back({ {  h, 0.0f,  h }, { 0.0f, 1.0f, 0.0f }, { t,    t    } });
	vertices.push_back({ { -h, 0.0f,  h }, { 0.0f, 1.0f, 0.0f }, { 0.0f, t    } });

	indices.insert(indices.end(), { 0, 2, 1, 0, 3, 2 });
}

struct Mesh {
	uint32_t first_index;
	uint32_t index_count;
	int32_t vertex_offset;
};

Mesh meshes[object_count];


struct Settings {
	float camera_position[3] = { 0.0f, 3.0f, 7.0f };
	float camera_yaw = 0.0f;
	float camera_pitch = -23.0f;
	float camera_fov = 60.0f;

	float light_azimuth = 40.0f;
	float light_elevation = 35.0f;
	float light_color[3] = { 1.0f, 1.0f, 1.0f };
	float light_intensity = 1.2f;

	float ambient[3] = { 0.15f, 0.15f, 0.18f };

	float specular[3] = { 0.6f, 0.6f, 0.6f };
	float shininess = 32.0f;

	float shadow_area = 10.0f;
	float shadow_bias = 0.003f;
};

Settings settings;


struct Texture {
	VkImage image = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;
	VkSampler sampler = VK_NULL_HANDLE;
};

Texture textures[object_count];

VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet descriptor_sets[object_count] = {};

VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;
VkPipeline shadow_pipeline = VK_NULL_HANDLE;

VkBuffer vertex_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_allocation = VK_NULL_HANDLE;
VkBuffer index_buffer = VK_NULL_HANDLE;
VmaAllocation index_allocation = VK_NULL_HANDLE;

VkBuffer scene_buffer = VK_NULL_HANDLE;
VmaAllocation scene_allocation = VK_NULL_HANDLE;

VkBuffer model_buffer = VK_NULL_HANDLE;
VmaAllocation model_allocation = VK_NULL_HANDLE;
VkDeviceSize model_stride = 0;

VkImage shadow_image = VK_NULL_HANDLE;
VmaAllocation shadow_allocation = VK_NULL_HANDLE;
VkImageView shadow_view = VK_NULL_HANDLE;
VkSampler shadow_sampler = VK_NULL_HANDLE;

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

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                  VmaAllocationCreateFlags flags, VmaMemoryUsage memory_usage,
                  VkBuffer& buffer, VmaAllocation& allocation) {
	auto& context = graphics::internal::context;

	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.flags = flags,
		.usage = memory_usage,
	};

	if (vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info,
	                    &buffer, &allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan buffer\n";
		return false;
	}

	return true;
}

bool createHostBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                      VkBuffer& buffer, VmaAllocation& allocation) {
	return createBuffer(size, usage, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
	                    VMA_MEMORY_USAGE_AUTO, buffer, allocation);
}

void destroyBuffer(VkBuffer& buffer, VmaAllocation& allocation) {
	if (buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(graphics::internal::context.allocator, buffer, allocation);
		buffer = VK_NULL_HANDLE;
		allocation = VK_NULL_HANDLE;
	}
}

template <typename Record>
bool submitOneTime(Record record) {
	auto& context = graphics::internal::context;

	const VkCommandPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
		.queueFamilyIndex = context.graphics_queue_index,
	};

	VkCommandPool pool = VK_NULL_HANDLE;
	if (vkCreateCommandPool(context.device, &pool_info, nullptr, &pool) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan command pool\n";
		return false;
	}

	const VkCommandBufferAllocateInfo allocate_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};

	VkCommandBuffer cmd = VK_NULL_HANDLE;
	bool ok = vkAllocateCommandBuffers(context.device, &allocate_info, &cmd) == VK_SUCCESS;

	if (ok) {
		const VkCommandBufferBeginInfo begin = {
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
			.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
		};
		vkBeginCommandBuffer(cmd, &begin);
		record(cmd);
		vkEndCommandBuffer(cmd);

		const VkSubmitInfo submit = {
			.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
			.commandBufferCount = 1,
			.pCommandBuffers = &cmd,
		};
		ok = vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS;
		if (ok) {
			vkQueueWaitIdle(context.graphics_queue);
		}
	}

	if (!ok) {
		std::cerr << "Failed to execute one-time Vulkan commands\n";
	}

	vkDestroyCommandPool(context.device, pool, nullptr);
	return ok;
}

bool uploadToDeviceBuffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage,
                          VkBuffer& buffer, VmaAllocation& allocation) {
	auto& context = graphics::internal::context;

	VkBuffer staging = VK_NULL_HANDLE;
	VmaAllocation staging_allocation = VK_NULL_HANDLE;

	if (!createHostBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging, staging_allocation)) {
		return false;
	}

	bool ok = vmaCopyMemoryToAllocation(context.allocator, data, staging_allocation, 0, size) == VK_SUCCESS;

	ok = ok && createBuffer(size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0,
	                        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, buffer, allocation);

	ok = ok && submitOneTime([&](VkCommandBuffer cmd) {
		const VkBufferCopy region = { .srcOffset = 0, .dstOffset = 0, .size = size };
		vkCmdCopyBuffer(cmd, staging, buffer, 1, &region);
	});

	destroyBuffer(staging, staging_allocation);

	if (!ok) {
		std::cerr << "Failed to upload data to GPU buffer\n";
	}
	return ok;
}

void transitionImage(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect,
                     VkImageLayout old_layout, VkImageLayout new_layout,
                     VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
                     VkAccessFlags src_access, VkAccessFlags dst_access) {
	const VkImageMemoryBarrier barrier = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = src_access,
		.dstAccessMask = dst_access,
		.oldLayout = old_layout,
		.newLayout = new_layout,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = image,
		.subresourceRange = { aspect, 0, 1, 0, 1 },
	};

	vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

bool createTexture(const char* path, bool repeat_v, Texture& texture) {
	auto& context = graphics::internal::context;

	int width = 0, height = 0, channels = 0;
	stbi_uc* pixels = stbi_load(path, &width, &height, &channels, STBI_rgb_alpha);
	if (pixels == nullptr) {
		std::cerr << "Failed to load texture '" << path << "': " << stbi_failure_reason()
		          << ". Run the app from the project root\n";
		return false;
	}

	const VkDeviceSize size = VkDeviceSize(width) * VkDeviceSize(height) * 4;

	VkBuffer staging = VK_NULL_HANDLE;
	VmaAllocation staging_allocation = VK_NULL_HANDLE;

	bool ok = createHostBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging, staging_allocation);
	ok = ok && vmaCopyMemoryToAllocation(context.allocator, pixels, staging_allocation, 0, size) == VK_SUCCESS;

	stbi_image_free(pixels);

	if (ok) {
		const VkImageCreateInfo image_info = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
			.imageType = VK_IMAGE_TYPE_2D,
			.format = VK_FORMAT_R8G8B8A8_SRGB,
			.extent = { uint32_t(width), uint32_t(height), 1 },
			.mipLevels = 1,
			.arrayLayers = 1,
			.samples = VK_SAMPLE_COUNT_1_BIT,
			.tiling = VK_IMAGE_TILING_OPTIMAL,
			.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
			.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
			.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		};

		const VmaAllocationCreateInfo allocation_info = {
			.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
		};

		ok = vmaCreateImage(context.allocator, &image_info, &allocation_info,
		                    &texture.image, &texture.allocation, nullptr) == VK_SUCCESS;
		if (!ok) {
			std::cerr << "Failed to create Vulkan image\n";
		}
	}

	ok = ok && submitOneTime([&](VkCommandBuffer cmd) {
		transitionImage(cmd, texture.image, VK_IMAGE_ASPECT_COLOR_BIT,
		                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
		                0, VK_ACCESS_TRANSFER_WRITE_BIT);

		const VkBufferImageCopy region = {
			.bufferOffset = 0,
			.bufferRowLength = 0,
			.bufferImageHeight = 0,
			.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
			.imageOffset = { 0, 0, 0 },
			.imageExtent = { uint32_t(width), uint32_t(height), 1 },
		};
		vkCmdCopyBufferToImage(cmd, staging, texture.image,
		                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

		transitionImage(cmd, texture.image, VK_IMAGE_ASPECT_COLOR_BIT,
		                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
		                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
	});

	destroyBuffer(staging, staging_allocation);

	if (!ok) {
		return false;
	}

	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = texture.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_SRGB,
		.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
	};
	if (vkCreateImageView(context.device, &view_info, nullptr, &texture.view) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan image view\n";
		return false;
	}

	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeV = repeat_v ? VK_SAMPLER_ADDRESS_MODE_REPEAT : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.anisotropyEnable = VK_FALSE,
		.maxAnisotropy = 1.0f,
		.minLod = 0.0f,
		.maxLod = 0.0f,
		.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK,
	};
	if (vkCreateSampler(context.device, &sampler_info, nullptr, &texture.sampler) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan sampler\n";
		return false;
	}

	return true;
}

void destroyTexture(Texture& texture) {
	auto& context = graphics::internal::context;

	if (texture.sampler != VK_NULL_HANDLE) {
		vkDestroySampler(context.device, texture.sampler, nullptr);
		texture.sampler = VK_NULL_HANDLE;
	}
	if (texture.view != VK_NULL_HANDLE) {
		vkDestroyImageView(context.device, texture.view, nullptr);
		texture.view = VK_NULL_HANDLE;
	}
	if (texture.image != VK_NULL_HANDLE) {
		vmaDestroyImage(context.allocator, texture.image, texture.allocation);
		texture.image = VK_NULL_HANDLE;
		texture.allocation = VK_NULL_HANDLE;
	}
}

bool createShadowMap() {
	auto& context = graphics::internal::context;

	VkFormatProperties format_properties;
	vkGetPhysicalDeviceFormatProperties(context.physical_device, shadow_map_format, &format_properties);

	const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
	                                      VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
	if ((format_properties.optimalTilingFeatures & required) != required) {
		std::cerr << "Depth format D32_SFLOAT is not supported for shadow maps\n";
		return false;
	}

	const bool linear = (format_properties.optimalTilingFeatures &
	                     VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;

	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = shadow_map_format,
		.extent = { shadow_map_size, shadow_map_size, 1 },
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
	};

	if (vmaCreateImage(context.allocator, &image_info, &allocation_info,
	                   &shadow_image, &shadow_allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow map image\n";
		return false;
	}

	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = shadow_image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = shadow_map_format,
		.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 },
	};
	if (vkCreateImageView(context.device, &view_info, nullptr, &shadow_view) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow map image view\n";
		return false;
	}

	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
		.minFilter = linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.anisotropyEnable = VK_FALSE,
		.maxAnisotropy = 1.0f,
		.compareEnable = VK_TRUE,
		.compareOp = VK_COMPARE_OP_LESS,
		.minLod = 0.0f,
		.maxLod = 0.0f,
		.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
	};
	if (vkCreateSampler(context.device, &sampler_info, nullptr, &shadow_sampler) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow map sampler\n";
		return false;
	}

	return true;
}

bool createDescriptors() {
	auto& context = graphics::internal::context;

	const VkDescriptorSetLayoutBinding bindings[] = {
		{
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 2,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 3,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
	};

	const VkDescriptorSetLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = sizeof(bindings) / sizeof(bindings[0]),
		.pBindings = bindings,
	};

	if (vkCreateDescriptorSetLayout(context.device, &layout_info, nullptr,
	                                &descriptor_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan descriptor set layout\n";
		return false;
	}

	const VkDescriptorPoolSize pool_sizes[] = {
		{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, object_count },
		{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, object_count },
		{ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2 * object_count },
	};

	const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = object_count,
		.poolSizeCount = sizeof(pool_sizes) / sizeof(pool_sizes[0]),
		.pPoolSizes = pool_sizes,
	};

	if (vkCreateDescriptorPool(context.device, &pool_info, nullptr,
	                           &descriptor_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan descriptor pool\n";
		return false;
	}

	VkDescriptorSetLayout layouts[object_count];
	for (uint32_t i = 0; i < object_count; ++i) {
		layouts[i] = descriptor_set_layout;
	}

	const VkDescriptorSetAllocateInfo allocate_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = object_count,
		.pSetLayouts = layouts,
	};

	if (vkAllocateDescriptorSets(context.device, &allocate_info, descriptor_sets) != VK_SUCCESS) {
		std::cerr << "Failed to allocate Vulkan descriptor sets\n";
		return false;
	}

	const VkDescriptorBufferInfo scene_info = {
		.buffer = scene_buffer,
		.offset = 0,
		.range = sizeof(SceneUBO),
	};

	const VkDescriptorBufferInfo model_info = {
		.buffer = model_buffer,
		.offset = 0,
		.range = sizeof(ModelUBO),
	};

	const VkDescriptorImageInfo shadow_info = {
		.sampler = shadow_sampler,
		.imageView = shadow_view,
		.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
	};

	for (uint32_t i = 0; i < object_count; ++i) {
		const VkDescriptorImageInfo albedo_info = {
			.sampler = textures[i].sampler,
			.imageView = textures[i].view,
			.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		};

		const VkWriteDescriptorSet writes[] = {
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = descriptor_sets[i],
				.dstBinding = 0,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
				.pBufferInfo = &scene_info,
			},
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = descriptor_sets[i],
				.dstBinding = 1,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
				.pBufferInfo = &model_info,
			},
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = descriptor_sets[i],
				.dstBinding = 2,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
				.pImageInfo = &albedo_info,
			},
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = descriptor_sets[i],
				.dstBinding = 3,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
				.pImageInfo = &shadow_info,
			},
		};

		vkUpdateDescriptorSets(context.device, sizeof(writes) / sizeof(writes[0]), writes, 0, nullptr);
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

	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &descriptor_set_layout,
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

		const VkVertexInputAttributeDescription attributes[] = {
			{
				.location = 0,
				.binding = 0,
				.format = VK_FORMAT_R32G32B32_SFLOAT,
				.offset = offsetof(Vertex, position),
			},
			{
				.location = 1,
				.binding = 0,
				.format = VK_FORMAT_R32G32B32_SFLOAT,
				.offset = offsetof(Vertex, normal),
			},
			{
				.location = 2,
				.binding = 0,
				.format = VK_FORMAT_R32G32_SFLOAT,
				.offset = offsetof(Vertex, uv),
			},
		};

		const VkPipelineVertexInputStateCreateInfo vertex_input = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
			.vertexBindingDescriptionCount = 1,
			.pVertexBindingDescriptions = &binding,
			.vertexAttributeDescriptionCount = sizeof(attributes) / sizeof(attributes[0]),
			.pVertexAttributeDescriptions = attributes,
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

bool createShadowPipeline() {
	auto& context = graphics::internal::context;

	VkShaderModule vert = VK_NULL_HANDLE;
	if (!loadShader("shaders/shadow.vert.spv", vert)) {
		return false;
	}

	const VkPipelineShaderStageCreateInfo stage = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		.stage = VK_SHADER_STAGE_VERTEX_BIT,
		.module = vert,
		.pName = "main",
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

	const VkPipelineColorBlendStateCreateInfo color_blend = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 0,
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

	const VkPipelineRenderingCreateInfo rendering_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
		.colorAttachmentCount = 0,
		.depthAttachmentFormat = shadow_map_format,
		.stencilAttachmentFormat = VK_FORMAT_UNDEFINED,
	};

	const VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.pNext = &rendering_info,
		.stageCount = 1,
		.pStages = &stage,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisample,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blend,
		.pDynamicState = &dynamic,
		.layout = pipeline_layout,
		.renderPass = VK_NULL_HANDLE,
		.subpass = 0,
	};

	const bool ok = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info,
	                                          nullptr, &shadow_pipeline) == VK_SUCCESS;
	if (!ok) {
		std::cerr << "Failed to create shadow graphics pipeline\n";
	}

	vkDestroyShaderModule(context.device, vert, nullptr);
	return ok;
}

void destroyResources() {
	auto& context = graphics::internal::context;

	if (shadow_pipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, shadow_pipeline, nullptr);
		shadow_pipeline = VK_NULL_HANDLE;
	}
	if (pipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, pipeline, nullptr);
		pipeline = VK_NULL_HANDLE;
	}
	if (pipeline_layout != VK_NULL_HANDLE) {
		vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
		pipeline_layout = VK_NULL_HANDLE;
	}
	if (descriptor_pool != VK_NULL_HANDLE) {
		vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
		descriptor_pool = VK_NULL_HANDLE;
		for (auto& set : descriptor_sets) {
			set = VK_NULL_HANDLE;
		}
	}
	if (descriptor_set_layout != VK_NULL_HANDLE) {
		vkDestroyDescriptorSetLayout(context.device, descriptor_set_layout, nullptr);
		descriptor_set_layout = VK_NULL_HANDLE;
	}

	if (shadow_sampler != VK_NULL_HANDLE) {
		vkDestroySampler(context.device, shadow_sampler, nullptr);
		shadow_sampler = VK_NULL_HANDLE;
	}
	if (shadow_view != VK_NULL_HANDLE) {
		vkDestroyImageView(context.device, shadow_view, nullptr);
		shadow_view = VK_NULL_HANDLE;
	}
	if (shadow_image != VK_NULL_HANDLE) {
		vmaDestroyImage(context.allocator, shadow_image, shadow_allocation);
		shadow_image = VK_NULL_HANDLE;
		shadow_allocation = VK_NULL_HANDLE;
	}

	for (auto& texture : textures) {
		destroyTexture(texture);
	}

	destroyBuffer(model_buffer, model_allocation);
	destroyBuffer(scene_buffer, scene_allocation);
	destroyBuffer(vertex_buffer, vertex_allocation);
	destroyBuffer(index_buffer, index_allocation);
}

}

bool initialize() {
	auto& context = graphics::internal::context;

	std::vector<Vertex> vertices;
	std::vector<uint16_t> indices;

	generateSphere(vertices, indices);
	meshes[object_sphere] = { 0, uint32_t(indices.size()), 0 };

	const uint32_t sphere_vertex_count = uint32_t(vertices.size());
	const uint32_t sphere_index_count = uint32_t(indices.size());

	generateFloor(vertices, indices);
	meshes[object_floor] = { sphere_index_count, uint32_t(indices.size()) - sphere_index_count,
	                         int32_t(sphere_vertex_count) };

	VkPhysicalDeviceProperties properties;
	vkGetPhysicalDeviceProperties(context.physical_device, &properties);
	const VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
	model_stride = (sizeof(ModelUBO) + alignment - 1) / alignment * alignment;

	if (!uploadToDeviceBuffer(vertices.data(), vertices.size() * sizeof(Vertex),
	                          VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertex_buffer, vertex_allocation) ||
	    !uploadToDeviceBuffer(indices.data(), indices.size() * sizeof(uint16_t),
	                          VK_BUFFER_USAGE_INDEX_BUFFER_BIT, index_buffer, index_allocation) ||
	    !createHostBuffer(sizeof(SceneUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
	                      scene_buffer, scene_allocation) ||
	    !createHostBuffer(model_stride * object_count, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
	                      model_buffer, model_allocation) ||
	    !createTexture(sphere_texture_path, false, textures[object_sphere]) ||
	    !createTexture(floor_texture_path, true, textures[object_floor]) ||
	    !createShadowMap() ||
	    !createDescriptors() ||
	    !createPipeline() ||
	    !createShadowPipeline()) {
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

	ImGui::Begin("Camera and lighting");

	ImGui::Text("FPS: %.1f", double(ImGui::GetIO().Framerate));

	if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Position", settings.camera_position, 0.05f);
		ImGui::SliderFloat("Yaw", &settings.camera_yaw, -180.0f, 180.0f);
		ImGui::SliderFloat("Pitch", &settings.camera_pitch, -89.0f, 89.0f);
		ImGui::SliderFloat("FOV", &settings.camera_fov, 20.0f, 120.0f);
	}

	if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::SliderFloat("Azimuth", &settings.light_azimuth, -180.0f, 180.0f);
		ImGui::SliderFloat("Elevation", &settings.light_elevation, -90.0f, 90.0f);
		ImGui::ColorEdit3("Light color", settings.light_color);
		ImGui::SliderFloat("Intensity", &settings.light_intensity, 0.0f, 10.0f);
	}

	if (ImGui::CollapsingHeader("Ambient light", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::ColorEdit3("Ambient color", settings.ambient);
	}

	if (ImGui::CollapsingHeader("Material (Blinn-Phong)", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::Text("Albedo: textures");
		ImGui::ColorEdit3("Specular color", settings.specular);
		ImGui::SliderFloat("Shininess", &settings.shininess, 1.0f, 256.0f);
	}

	if (ImGui::CollapsingHeader("Shadows", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::SliderFloat("Shadow area", &settings.shadow_area, 2.0f, 30.0f);
		ImGui::SliderFloat("Depth bias", &settings.shadow_bias, 0.0f, 0.02f, "%.4f");
	}

	ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
	if (fd.command_buffer == VK_NULL_HANDLE) {
		return;
	}

	auto& context = graphics::internal::context;
	const VkCommandBuffer cmd = fd.command_buffer;

	constexpr float deg_to_rad = pi / 180.0f;

	const float aspect = float(context.swapchain_extent.width) /
	                     float(context.swapchain_extent.height);

	const Mat4 view = rotationX(-settings.camera_pitch * deg_to_rad) *
	                  rotationY(-settings.camera_yaw * deg_to_rad) *
	                  translation(-settings.camera_position[0],
	                              -settings.camera_position[1],
	                              -settings.camera_position[2]);

	const Mat4 projection = perspective(settings.camera_fov * deg_to_rad, aspect, 0.1f, 100.0f);

	const float azimuth = settings.light_azimuth * deg_to_rad;
	const float elevation = settings.light_elevation * deg_to_rad;
	const Vec3 to_light = {
		std::cos(elevation) * std::sin(azimuth),
		std::sin(elevation),
		std::cos(elevation) * std::cos(azimuth),
	};

	const Vec3 sun_up = (std::fabs(to_light.y) > 0.99f) ? Vec3{ 0.0f, 0.0f, 1.0f } : Vec3{ 0.0f, 1.0f, 0.0f };
	const Mat4 light_view = lookAt(to_light * light_distance, { 0.0f, 0.0f, 0.0f }, sun_up);
	const float area = settings.shadow_area;
	const Mat4 light_projection = orthographic(-area, area, -area, area, 0.1f, 2.0f * light_distance);

	SceneUBO scene{};
	scene.view_proj = projection * view;
	scene.light_view_proj = light_projection * light_view;
	scene.shadow[0] = settings.shadow_bias;
	for (int i = 0; i < 3; ++i) {
		scene.camera_pos[i] = settings.camera_position[i];
		scene.light_color[i] = settings.light_color[i] * settings.light_intensity;
		scene.ambient[i] = settings.ambient[i];
	}
	scene.light_dir[0] = to_light.x;
	scene.light_dir[1] = to_light.y;
	scene.light_dir[2] = to_light.z;

	vmaCopyMemoryToAllocation(context.allocator, &scene, scene_allocation, 0, sizeof(scene));

	ModelUBO objects[object_count]{};

	objects[object_sphere].model = rotationY(float(current_time) * 0.3f);
	for (int c = 0; c < 3; ++c) {
		objects[object_sphere].specular[c] = settings.specular[c];
	}
	objects[object_sphere].specular[3] = settings.shininess;

	objects[object_floor].model = translation(0.0f, floor_height, 0.0f);
	for (int c = 0; c < 3; ++c) {
		objects[object_floor].specular[c] = 0.1f;
	}
	objects[object_floor].specular[3] = 16.0f;

	for (uint32_t i = 0; i < object_count; ++i) {
		vmaCopyMemoryToAllocation(context.allocator, &objects[i], model_allocation,
		                          i * model_stride, sizeof(ModelUBO));
	}

	const VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(cmd, &begin);

	const VkDeviceSize vertex_offset = 0;

	const auto draw_scene = [&](bool shadow_pass) {
		vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer, &vertex_offset);
		vkCmdBindIndexBuffer(cmd, index_buffer, 0, VK_INDEX_TYPE_UINT16);

		for (uint32_t i = 0; i < object_count; ++i) {
			const uint32_t dynamic_offset = uint32_t(i * model_stride);
			const VkDescriptorSet set = shadow_pass ? descriptor_sets[0] : descriptor_sets[i];

			vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
			                        0, 1, &set, 1, &dynamic_offset);

			vkCmdDrawIndexed(cmd, meshes[i].index_count, 1, meshes[i].first_index,
			                 meshes[i].vertex_offset, 0);
		}
	};


	transitionImage(cmd, shadow_image, VK_IMAGE_ASPECT_DEPTH_BIT,
	                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
	                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
	                VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

	const VkRenderingAttachmentInfo depth_attachment = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = shadow_view,
		.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
		.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.clearValue = { .depthStencil = { 1.0f, 0 } },
	};

	const VkRect2D shadow_area_rect = { .offset = { 0, 0 }, .extent = { shadow_map_size, shadow_map_size } };

	const VkRenderingInfo rendering_info = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
		.renderArea = shadow_area_rect,
		.layerCount = 1,
		.colorAttachmentCount = 0,
		.pDepthAttachment = &depth_attachment,
	};

	vkCmdBeginRendering(cmd, &rendering_info);

	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);

	const VkViewport shadow_viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = float(shadow_map_size),
		.height = float(shadow_map_size),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	vkCmdSetViewport(cmd, 0, 1, &shadow_viewport);
	vkCmdSetScissor(cmd, 0, 1, &shadow_area_rect);

	draw_scene(true);

	vkCmdEndRendering(cmd);

	transitionImage(cmd, shadow_image, VK_IMAGE_ASPECT_DEPTH_BIT,
	                VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
	                VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);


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

	draw_scene(false);

	vkCmdEndRenderPass(cmd);
	vkEndCommandBuffer(cmd);
}

}
