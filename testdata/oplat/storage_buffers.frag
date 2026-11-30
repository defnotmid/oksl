#version 310 es
precision highp float;

// Read-only storage buffers (tools/gpu_parity binds its test words to
// each): struct elements at their Odin offsets, a loop whose trip count
// is a buffer word, and a helper reading by index.
struct Cell { vec3 tint; float weight; vec2 offset; };
push CellsPush {
    readonly Cell* cells;
    readonly uint* words;
} p;

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;

uint word(int i) { return p.words[i]; }

void main() {
    ivec2 q = ivec2(uv * vec2(16.0, 9.0));
    Cell c = p.cells[q.y * 16 + q.x];
    int n = int(word(q.x * 5 + q.y) >> 16u) & 7;
    float acc = 0.0;
    for (int k = 0; k < n; k++) {
        acc += p.cells[k + q.y].weight;
    }
    color = vec4(c.tint * c.weight + vec3(c.offset, acc / 8.0), 1.0);
}
