#version 450

layout(set = 0, binding = 0) uniform Scene {
	mat4 view_proj;
	mat4 light_view_proj;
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

// Текстура альбедо (изображение + сэмплер)
layout(set = 0, binding = 2) uniform sampler2D albedo_texture;

// Карта теней: глубина с точки зрения солнца вместе с сэмплером со сравнением глубины.
// texture() для sampler2DShadow сам сравнивает переданную глубину с картой
// и возвращает 1.0 (свет) или 0.0 (тень).
layout(set = 0, binding = 3) uniform sampler2DShadow shadow_map;

layout(location = 0) in vec3 in_world_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

layout(location = 0) out vec4 out_color;

void main() {
	vec3 albedo = texture(albedo_texture, in_uv).rgb;

	vec3 N = normalize(in_normal);
	vec3 V = normalize(scene.camera_pos.xyz - in_world_position);
	vec3 L = normalize(scene.light_dir.xyz);
	vec3 H = normalize(L + V);

	float n_dot_l = max(dot(N, L), 0.0);

	// --- Тень ---
	// 1. Положение точки в системе координат солнца
	vec4 light_clip = scene.light_view_proj * vec4(in_world_position, 1.0);
	vec3 proj = light_clip.xyz / light_clip.w;

	// 2. Координаты в карте теней: из [-1, 1] в [0, 1]; z - глубина точки с точки зрения солнца
	vec2 shadow_uv = proj.xy * 0.5 + 0.5;

	// 3. Сдвиг глубины (depth bias) убирает самозатенение: чем острее угол падения света, тем он больше
	float bias = max(scene.shadow.x * (1.0 - n_dot_l), scene.shadow.x * 0.1);

	// 4. Сравнение: 1.0 - точка освещена, 0.0 - перед ней есть объект, перекрывающий свет
	float lit = texture(shadow_map, vec3(shadow_uv, proj.z - bias));

	// За дальней плоскостью проекции солнца тени нет
	if (proj.z > 1.0) {
		lit = 1.0;
	}

	// --- Блинн-Фонг ---
	float spec_factor = 0.0;
	if (n_dot_l > 0.0) {
		spec_factor = pow(max(dot(N, H), 0.0), object.specular.w);
	}

	vec3 ambient  = scene.ambient.rgb * albedo;
	vec3 diffuse  = albedo * n_dot_l;
	vec3 specular = object.specular.rgb * spec_factor;

	// Тень гасит только прямой свет: рассеянный свет (ambient) остаётся
	vec3 color = ambient + lit * scene.light_color.rgb * (diffuse + specular);
	out_color = vec4(color, 1.0);
}
