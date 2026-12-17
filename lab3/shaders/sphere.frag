#version 450

layout(set = 0, binding = 0) uniform Scene {
	mat4 view_proj;
	vec4 camera_pos;
	vec4 light_dir;
	vec4 light_color;
	vec4 ambient;
} scene;

layout(set = 0, binding = 1) uniform Model {
	mat4 model;
	vec4 specular;
} object;

// Текстура (изображение + сэмплер): теперь это альбедо вместо сплошного цвета
layout(set = 0, binding = 2) uniform sampler2D albedo_texture;

layout(location = 0) in vec3 in_world_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

layout(location = 0) out vec4 out_color;

void main() {
	// Альбедо берём из текстуры по текстурным координатам пикселя
	vec3 albedo = texture(albedo_texture, in_uv).rgb;

	vec3 N = normalize(in_normal);
	vec3 V = normalize(scene.camera_pos.xyz - in_world_position);
	vec3 L = normalize(scene.light_dir.xyz);
	vec3 H = normalize(L + V);

	float n_dot_l = max(dot(N, L), 0.0);

	float spec_factor = 0.0;
	if (n_dot_l > 0.0) {
		spec_factor = pow(max(dot(N, H), 0.0), object.specular.w);
	}

	vec3 ambient  = scene.ambient.rgb * albedo;
	vec3 diffuse  = albedo * n_dot_l;
	vec3 specular = object.specular.rgb * spec_factor;

	vec3 color = ambient + scene.light_color.rgb * (diffuse + specular);
	out_color = vec4(color, 1.0);
}
