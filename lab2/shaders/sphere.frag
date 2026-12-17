#version 450

layout(set = 0, binding = 0) uniform Scene {
	mat4 model;
	mat4 view_proj;
	vec4 camera_pos;
	vec4 light_dir;
	vec4 light_color;
	vec4 ambient;
	vec4 albedo;
	vec4 specular;
} scene;

layout(location = 0) in vec3 in_world_position;
layout(location = 1) in vec3 in_normal;

layout(location = 0) out vec4 out_color;

void main() {
	// Интерполированная нормаль нужно заново привести к единичной длине
	vec3 N = normalize(in_normal);
	vec3 V = normalize(scene.camera_pos.xyz - in_world_position); // на камеру
	vec3 L = normalize(scene.light_dir.xyz);                      // на источник света
	vec3 H = normalize(L + V);                                    // вектор половинного угла

	float n_dot_l = max(dot(N, L), 0.0);

	// Блик: Блинн-Фонг. Не даём блику появляться на неосвещённой стороне
	float spec_factor = 0.0;
	if (n_dot_l > 0.0) {
		spec_factor = pow(max(dot(N, H), 0.0), scene.specular.w);
	}

	vec3 ambient  = scene.ambient.rgb * scene.albedo.rgb;
	vec3 diffuse  = scene.albedo.rgb * n_dot_l;
	vec3 specular = scene.specular.rgb * spec_factor;

	vec3 color = ambient + scene.light_color.rgb * (diffuse + specular);
	out_color = vec4(color, 1.0);
}
