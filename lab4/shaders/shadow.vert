#version 450

// Вершинный шейдер для генерации карты теней (вид из «солнца»).
// Фрагментного шейдера у этого конвейера нет: нужна только глубина.

layout(location = 0) in vec3 in_position;

// Блоки объявлены так же, как в основных шейдерах: конвейер теней использует
// тот же layout набора дескрипторов.
layout(set = 0, binding = 0) uniform Scene {
	mat4 view_proj;
	mat4 light_view_proj;  // ортографическая проекция * LookAt солнца
	vec4 camera_pos;
	vec4 light_dir;
	vec4 light_color;
	vec4 ambient;
	vec4 shadow;
} scene;

layout(set = 0, binding = 1) uniform Model {
	mat4 model;
	vec4 specular;
} object;

void main() {
	// Проецируем геометрию с точки зрения источника света
	gl_Position = scene.light_view_proj * object.model * vec4(in_position, 1.0);
}
