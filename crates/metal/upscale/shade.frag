#version 450
#extension GL_EXT_samplerless_texture_functions : require
// ROSEMARY_CORNER_SHADOWS: what a scene is multiplied by, from how open shade.comp
// found it.

layout(binding = 0) uniform texture2D depth;
layout(binding = 2, rg16f) uniform readonly image2D even;
layout(location = 0) out vec4 factor;

layout(push_constant) uniform Params {
    vec4 lens;
    uvec2 size;
    uint stage;
} p;

// Studs away it fades from and is gone by, where a game may have fog.
const float FADES = 120.0;
const float GONE = 300.0;

void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    float stored = texelFetch(depth, at, 0).x;
    float away = p.lens.z / max(stored, 1e-9);
    if (away >= GONE) {
        discard;
    }
    ivec2 last = ivec2((p.size + 1) / 2) - 1;
    // The nearest four, by how near.
    vec2 from = (vec2(at) - 0.5) / 2.0;
    ivec2 first = ivec2(floor(from));
    vec2 part = from - vec2(first);
    float sum = 0.0;
    float weights = 1e-6;
    for (int i = 0; i < 4; i++) {
        ivec2 step = ivec2(i & 1, i >> 1);
        vec2 beside = imageLoad(even, clamp(first + step, ivec2(0), last)).xy;
        vec2 near = mix(1.0 - part, part, vec2(step));
        float alike = max(1.0 - abs(beside.y - away) / (0.03 * away + 0.1), 1e-3);
        float weight = near.x * near.y * alike;
        sum += beside.x * weight;
        weights += weight;
    }
    float left = (1.0 - smoothstep(FADES, GONE, away));
    // A scene is kept as the square root of its light.
    factor = vec4(vec3(sqrt(mix(1.0, sum / weights, left))), 1.0);
}
