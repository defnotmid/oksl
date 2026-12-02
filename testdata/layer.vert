#version 310 es
// A layer quad vertex shader: pulls vertices from a 64-bit buffer pointer
// in the push block via gl_VertexID and transforms pixels (y down) into clip space.
precision highp float;

struct Layer_Vertex {
    vec2 position;
    vec2 uv;
};

push LayerPush {
    readonly Layer_Vertex* verts;
    // The target's size in pixels.
    vec2 size;
} p;

layout(location = 0) out vec2 vUv;

void main()
{
    Layer_Vertex v = p.verts[gl_VertexID];
    vUv = v.uv;
    gl_Position = vec4(2.0 * v.position.x / p.size.x - 1.0, 1.0 - 2.0 * v.position.y / p.size.y, 0.0, 1.0);
}
