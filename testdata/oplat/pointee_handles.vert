#version 300 es
struct Vertex {
	vec2 pos;
	vec2 uv;
};
struct Mat {
	texture2D albedo;
	sampler smp;
	vec4 tint;
};
push P {
	readonly Mat* mat;
	readonly Vertex* verts;
} d;
layout(location = 0) out vec2 v_uv;
void main() {
	Vertex v = d.verts[gl_VertexID];
	v_uv = v.uv;
	gl_Position = vec4(v.pos, 0.0, 1.0);
}
