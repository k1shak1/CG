#version 450

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;

// Параметры сцены, камеры, света и материала (один uniform-буфер).
// Раскладка std140: все поля - mat4 или vec4, поэтому выравнивание совпадает с C++.
layout(set = 0, binding = 0) uniform Scene {
	mat4 model;
	mat4 view_proj;
	vec4 camera_pos;   // xyz - позиция камеры в мировых координатах
	vec4 light_dir;    // xyz - единичный вектор НА источник света
	vec4 light_color;  // rgb - цвет, умноженный на интенсивность
	vec4 ambient;      // rgb - рассеянный свет
	vec4 albedo;       // rgb - диффузный цвет материала
	vec4 specular;     // rgb - цвет блика, w - коэффициент блика (shininess)
} scene;

layout(location = 0) out vec3 out_world_position;
layout(location = 1) out vec3 out_normal;

void main() {
	vec4 world_position = scene.model * vec4(in_position, 1.0);

	out_world_position = world_position.xyz;
	// Для поворотов и равномерного масштаба нормаль преобразуется той же матрицей
	out_normal = mat3(scene.model) * in_normal;

	gl_Position = scene.view_proj * world_position;
}
