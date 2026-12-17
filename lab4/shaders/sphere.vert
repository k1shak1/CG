#version 450

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

// Данные сцены: общие для всех объектов (обычный uniform-буфер)
layout(set = 0, binding = 0) uniform Scene {
	mat4 view_proj;
	mat4 light_view_proj;  // ортографическая проекция * LookAt солнца
	vec4 camera_pos;       // xyz - позиция камеры в мировых координатах
	vec4 light_dir;        // xyz - единичный вектор НА источник света
	vec4 light_color;      // rgb - цвет, умноженный на интенсивность
	vec4 ambient;          // rgb - рассеянный свет
	vec4 shadow;           // x - сдвиг глубины (depth bias)
} scene;

// Свойства модели: ДИНАМИЧЕСКИЙ uniform-буфер.
// Какой элемент массива читается, задаётся смещением в vkCmdBindDescriptorSets.
layout(set = 0, binding = 1) uniform Model {
	mat4 model;
	vec4 specular;     // rgb - цвет блика, w - коэффициент блика (shininess)
} object;

layout(location = 0) out vec3 out_world_position;
layout(location = 1) out vec3 out_normal;
layout(location = 2) out vec2 out_uv;

void main() {
	vec4 world_position = object.model * vec4(in_position, 1.0);

	out_world_position = world_position.xyz;
	out_normal = mat3(object.model) * in_normal;
	out_uv = in_uv;

	gl_Position = scene.view_proj * world_position;
}
