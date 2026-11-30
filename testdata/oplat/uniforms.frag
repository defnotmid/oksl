#version 310 es
precision highp float;

// User uniforms of several types, read alongside the built-ins.
push UniformsPush {
    vec3 iResolution;
    float iTime;
    float uScale;
    vec3 uTint;
    vec4 uPalette[3];
    mat2 uRot;
    int uMode;
    uint uInvert;
} p;

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 fragColor;

void main()
{
    vec2 fragCoord = vec2(uv.x * p.iResolution.x, (1.0 - uv.y) * p.iResolution.y);
    vec2 q = (fragCoord / p.iResolution.xy - 0.5) * p.uScale;
    q = p.uRot * q;
    int idx = int(clamp(floor((q.x + 0.5) * 3.0), 0.0, 2.0));
    vec3 col = p.uPalette[idx].rgb * p.uTint;
    if (p.uMode == 1) {
        col *= 0.5 + 0.5 * sin(q.y * 10.0 + p.iTime);
    }
    if (p.uInvert != 0u) {
        col = 1.0 - col;
    }
    fragColor = vec4(col, 1.0);
}
