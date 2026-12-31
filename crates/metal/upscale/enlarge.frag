#version 450
#extension GL_EXT_samplerless_texture_functions : require
// ROSEMARY_WORLD_SCALE: a scene that was drawn smaller, at the size it was meant for, and
// its depth. This is EASU of FidelityFX Super Resolution 1 (Copyright (c) 2021 Advanced
// Micro Devices, Inc., MIT licence), but for how it reads its source.

layout(binding = 0) uniform texture2D scene;
#ifdef METALFX
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 1, rgba16f) uniform writeonly image2D result;
#else
layout(binding = 1) uniform texture2D depth;
layout(location = 0) out vec4 color;
#endif

layout(push_constant) uniform Params {
    uvec2 from;
    uvec2 to;
#ifdef METALFX
    vec2 jitter;
    uint mode;
#endif
} p;

vec3 at(ivec2 texel) {
    vec3 rgb = texelFetch(scene, clamp(texel, ivec2(0), ivec2(p.from) - 1), 0).rgb;
#ifdef METALFX
    // EASU works in perceptual space. Undo both conversions on the way out.
    if (p.mode == 2) rgb /= 1.0 + max(rgb, vec3(0));
    if (p.mode != 0) rgb = sqrt(max(rgb, vec3(0)));
#endif
    return rgb;
}

float bright(vec3 of) {
    return of.r * 0.5 + of.g + of.b * 0.5;
}

// Which way the edge about one of the nearest four goes, and how much of one it is.
void find(inout vec2 way, inout float edge, float weight, float up, float left, float here, float right, float down) {
    vec2 along = vec2(right - left, down - up);
    vec2 most = max(abs(vec2(right, down) - here), abs(here - vec2(left, up)));
    vec2 much = clamp(abs(along) / max(most, 1e-5), 0.0, 1.0);
    way += along * weight;
    edge += dot(much * much, vec2(weight));
}

void tap(inout vec4 sum, vec2 off, vec2 way, vec2 stretch, float lobe, float clip, vec3 of) {
    vec2 v = vec2(dot(off, way), dot(off, vec2(-way.y, way.x))) * stretch;
    float square = min(dot(v, v), clip);
    float base = 0.4 * square - 1.0;
    float window = lobe * square - 1.0;
    float weight = (1.5625 * base * base - 0.5625) * window * window;
    sum += vec4(of * weight, weight);
}

void main() {
#ifdef METALFX
    if (any(greaterThanEqual(gl_GlobalInvocationID.xy, p.to))) return;
    vec2 from = (vec2(gl_GlobalInvocationID.xy) + 0.5) * vec2(p.from) / vec2(p.to) - 0.5 + p.jitter;
#else
    vec2 from = gl_FragCoord.xy * vec2(p.from) / vec2(p.to) - 0.5;
#endif
    ivec2 o = ivec2(floor(from));
    vec2 q = from - vec2(o);
    ivec2 nearest = clamp(ivec2(floor(from + 0.5)), ivec2(0), ivec2(p.from) - 1);
#ifndef METALFX
    gl_FragDepth = texelFetch(depth, nearest, 0).x;
#endif
    vec3 b = at(o + ivec2(0, -1)), c = at(o + ivec2(1, -1));
    vec3 e = at(o + ivec2(-1, 0)), f = at(o), g = at(o + ivec2(1, 0)), h = at(o + ivec2(2, 0));
    vec3 i = at(o + ivec2(-1, 1)), j = at(o + ivec2(0, 1)), k = at(o + ivec2(1, 1)), l = at(o + ivec2(2, 1));
    vec3 n = at(o + ivec2(0, 2)), m = at(o + ivec2(1, 2));
    float bL = bright(b), cL = bright(c), eL = bright(e), fL = bright(f), gL = bright(g), hL = bright(h);
    float iL = bright(i), jL = bright(j), kL = bright(k), lL = bright(l), nL = bright(n), mL = bright(m);
    vec2 way = vec2(0.0);
    float edge = 0.0;
    find(way, edge, (1.0 - q.x) * (1.0 - q.y), bL, eL, fL, gL, jL);
    find(way, edge, q.x * (1.0 - q.y), cL, fL, gL, hL, kL);
    find(way, edge, (1.0 - q.x) * q.y, fL, iL, jL, kL, nL);
    find(way, edge, q.x * q.y, gL, jL, kL, lL, mL);
    float square = dot(way, way);
    way = square < 1.0 / 32768.0 ? vec2(1.0, 0.0) : way * inversesqrt(square);
    edge = edge * edge * 0.25;
    float longest = 1.0 / max(abs(way.x), abs(way.y));
    vec2 stretch = vec2(1.0 + (longest - 1.0) * edge, 1.0 - 0.5 * edge);
    float lobe = 0.5 - 0.29 * edge;
    float clip = 1.0 / lobe;
    vec4 sum = vec4(0.0);
    tap(sum, vec2(0.0, -1.0) - q, way, stretch, lobe, clip, b);
    tap(sum, vec2(1.0, -1.0) - q, way, stretch, lobe, clip, c);
    tap(sum, vec2(-1.0, 1.0) - q, way, stretch, lobe, clip, i);
    tap(sum, vec2(0.0, 1.0) - q, way, stretch, lobe, clip, j);
    tap(sum, -q, way, stretch, lobe, clip, f);
    tap(sum, vec2(-1.0, 0.0) - q, way, stretch, lobe, clip, e);
    tap(sum, vec2(1.0, 1.0) - q, way, stretch, lobe, clip, k);
    tap(sum, vec2(2.0, 1.0) - q, way, stretch, lobe, clip, l);
    tap(sum, vec2(2.0, 0.0) - q, way, stretch, lobe, clip, h);
    tap(sum, vec2(1.0, 0.0) - q, way, stretch, lobe, clip, g);
    tap(sum, vec2(1.0, 2.0) - q, way, stretch, lobe, clip, m);
    tap(sum, vec2(0.0, 2.0) - q, way, stretch, lobe, clip, n);
    // No brighter or darker than the nearest four.
    vec3 least = min(min(f, g), min(j, k));
    vec3 most = max(max(f, g), max(j, k));
    vec3 rgb = clamp(sum.rgb / sum.a, least, most);
#ifdef METALFX
    if (p.mode != 0) rgb *= rgb;
    if (p.mode == 2) rgb /= max(1.0 - rgb, vec3(1e-6));
    imageStore(result, ivec2(gl_GlobalInvocationID.xy), vec4(rgb, texelFetch(scene, nearest, 0).a));
#else
    color = vec4(rgb, texelFetch(scene, nearest, 0).a);
#endif
}
