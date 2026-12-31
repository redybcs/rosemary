#version 460
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_ray_query : require
// ROSEMARY_OVERDRIVE: what stands about water, in the water. Roblox blends that over what
// is lit already, and has nothing but the sky in it.

#include "lamp.glsl"

layout(binding = 8) uniform texture2D drawn;
layout(binding = 9) uniform texture2D depth;
layout(binding = 11) uniform accelerationStructureEXT scene;
#define GLOSS 14
#include "gloss.glsl"
layout(location = 0) out vec4 color;

// Studs away that something may be seen in it.
const float FARTHEST = 4000.0;
// How steep its waves are, and how long the longest is.
const float STEEP = 0.025;
const float LONG = 9.0;

// Which way it faces: waves of a few lengths, across one another. They go by in time.
vec3 facing(vec2 at, float away) {
    vec2 slope = vec2(0.0);
    float time = float(p.stage) * 0.001;
    for (int i = 0; i < 5; i++) {
        float turn = float(i) * 2.4;
        vec2 along = vec2(cos(turn), sin(turn));
        float waves = 6.2831853 / LONG * exp2(float(i) * 0.7);
        // Those smaller than a pixel are not to be seen.
        float shown = clamp(1.0 - away * waves * 0.002, 0.0, 1.0);
        slope += along * cos(dot(at, along) * waves + time * sqrt(waves * 32.0)) * shown;
    }
    return normalize(vec3(-slope.x, 1.0 / STEEP, -slope.y));
}

void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    if (any(greaterThanEqual(at, ivec2(4096, 2304)))) {
        discard;
    }
    uint told = gloss[uint(at.y) * 4096u + uint(at.x)];
    if ((told & 4095u) != WATER) {
        discard;
    }
    float stored = uintBitsToFloat(told >> 12 << 10);
    // Something was drawn before it since.
    if (stored <= 0.0 || stored * 1.001 < texelFetch(depth, at, 0).x) {
        discard;
    }
    float away = away_of(stored);
    vec3 way = ray(gl_FragCoord.xy);
    vec3 here = eye() + way * away;
    if (way.y >= 0.0) {
        discard;
    }
    vec3 normal = facing(here.xz, away);
    vec3 from = normalize(way);
    vec3 to = reflect(from, normal);
    to = normalize(vec3(to.x, max(to.y, 0.005), to.z));
    vec3 start = here + vec3(0.0, 0.05 + 0.002 * away, 0.0);
    rayQueryEXT query;
    rayQueryInitializeEXT(query, scene, gl_RayFlagsOpaqueEXT, 0x01,
        in_picture(vec4(start, 1.0)), 0.02, in_picture(vec4(to, 0.0)), FARTHEST);
    while (rayQueryProceedEXT(query)) {
    }
    if (rayQueryGetIntersectionTypeEXT(query, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
        discard;
    }
    vec3 there = seen(start + to * rayQueryGetIntersectionTEXT(query, true) - eye());
    vec2 beside = abs(there.xy);
    if (there.z <= near_plane() || max(beside.x, beside.y) >= 1.0) {
        discard;
    }
    ivec2 met = min(ivec2((there.xy * vec2(0.5, -0.5) + 0.5) * vec2(p.size)), ivec2(p.size) - 1);
    // The picture shows something else there, and what is not in it is left as it was.
    if (abs(away_of(texelFetch(depth, met, 0).x) - there.z) > 0.25 + 0.02 * there.z) {
        discard;
    }
    // As much as Roblox has of the sky in it.
    float shows = clamp(0.78 - abs(dot(from, normal)) * 2.5, 0.0, 1.0) + 0.3;
    shows = min(shows, 1.0) * p.bounce * (1.0 - smoothstep(0.9, 1.0, max(beside.x, beside.y)));
    // Both are kept as the square root of their light.
    vec3 was = texelFetch(drawn, at, 0).rgb;
    vec3 is = texelFetch(drawn, met, 0).rgb;
    color = vec4(sqrt(mix(was * was, is * is, shows)), 1.0);
}
