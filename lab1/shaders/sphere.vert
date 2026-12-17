#version 450

layout(location = 0) in vec3 in_position;

layout(push_constant) uniform PushConstants {
	mat4 mvp; // модель * вид * проекция
	mat4 mv;  // модель * вид (позиция в системе координат камеры)
} pc;

layout(location = 0) out vec3 out_view_position;

void main() {
	out_view_position = (pc.mv * vec4(in_position, 1.0)).xyz;
	gl_Position = pc.mvp * vec4(in_position, 1.0);
}
