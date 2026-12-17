#version 450

layout(location = 0) in vec3 in_view_position;

layout(location = 0) out vec4 out_color;

void main() {
	// Плоская нормаль грани: считаем из производных позиции по экрану
	vec3 normal = normalize(cross(dFdx(in_view_position), dFdy(in_view_position)));
	// Камера в начале координат: нормаль должна смотреть на камеру
	if (dot(normal, -in_view_position) < 0.0) {
		normal = -normal;
	}

	const vec3 light_dir = normalize(vec3(0.4, 0.6, 1.0));
	const vec3 base_color = vec3(0.95, 0.55, 0.20);

	float diffuse = max(dot(normal, light_dir), 0.0);
	out_color = vec4(base_color * (0.15 + 0.85 * diffuse), 1.0);
}
