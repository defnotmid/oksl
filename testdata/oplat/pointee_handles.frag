#version 300 es
precision highp float;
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
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;
void main() {
	fragColor = texture(d.mat[0].albedo, d.mat[0].smp, v_uv) * d.mat[0].tint;
}
