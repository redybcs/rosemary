#version 460
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_GOOGLE_include_directive : require
// ROSEMARY_OVERDRIVE: a scene in the light bounce.comp found its surfaces to give one
// another; or, MIRRORED, with what is to be seen in them.

#include "lamp.glsl"

layout(binding = 0) uniform texture2D bounced;
layout(binding = 10) uniform texture2D even;
layout(binding = 7) uniform texture2D scene;
layout(binding = 8) uniform texture2D depth;
layout(location = 0) out vec4 color;

// No part gets darker or brighter than this many times.
const float LEAST = 0.2;
const float MOST = 3.0;

void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    float stored = texelFetch(depth, at, 0).x;
    if (stored <= 0.0) {
        discard;
    }
    float away = away_of(stored);
    ivec2 last = ivec2((p.size + 1) / 2) - 1;
    // The nearest four, by how near and whether they are as far away.
    vec2 from = (vec2(at) - 0.5) / 2.0;
    ivec2 first = ivec2(floor(from));
    vec2 part = from - vec2(first);
    vec3 sum = vec3(0.0);
    float weights = 1e-6;
    for (int i = 0; i < 4; i++) {
        ivec2 step = ivec2(i & 1, i >> 1);
        ivec2 beside = clamp(first + step, ivec2(0), last);
        vec2 near = mix(1.0 - part, part, vec2(step));
        float weight = near.x * near.y * max(1.0 - abs(texelFetch(bounced, beside, 0).a - away) / (0.03 * away + 0.1), 1e-3);
        sum += texelFetch(even, beside, 0).rgb * weight;
        weights += weight;
    }
    vec3 was = texelFetch(scene, at, 0).rgb;
#ifdef MIRRORED
    color = vec4(sqrt(clamp(was * was + p.bounce * globals[20].y * sum / weights, 0.0, 1.0)), 1.0);
    return;
#endif
    vec3 more = clamp(1.0 + p.bounce * sum / weights, LEAST, MOST);
    // A scene is kept as the square root of its light.
    color = vec4(min(was * sqrt(more), 1.0), 1.0);
}
