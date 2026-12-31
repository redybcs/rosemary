#version 450
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_GOOGLE_include_directive : require
// ROSEMARY_SHINE: a scene with its surfaces as uneven as they look, in the light of the
// lamp that lights each the most: turned down, Roblox has them even and dull. And over
// that, for ROSEMARY_LAMP_GLOW, the glow lamps.comp found.

#include "lamp.glsl"

layout(binding = 0) uniform texture2D small;
layout(binding = 6, r32ui) uniform readonly uimage2D brightest;
layout(binding = 7, rgba16f) uniform readonly image2D glow;
layout(binding = 8) uniform texture2D scene;
layout(binding = 9) uniform texture2D depth;
layout(binding = 10, rgba16f) uniform readonly image2D facing;
layout(location = 0) out vec4 color;

// Studs that what is bright in a texture stands out from what is dark, how rough a
// surface is, how much it reflects straight on, and studs away it is all gone by.
const float RELIEF = 0.05;
// Studs beside it that how uneven it is is told from: closer up single texels show, and
// where that is less than a pixel it is all too small to see.
const float GRAIN = 0.035;
const float ROUGH = 0.42;
// A texture darker than this stands out no more for it: its noise is no relief.
const float DARKEST = 0.2;
const float REFLECTS = 0.04;
const float FADES = 60.0;
const float GONE = 140.0;

vec3 place(ivec2 at) {
    return ray(vec2(at) + 0.5) * away_of(texelFetch(depth, at, 0).x);
}

float height(ivec2 at) {
    return dot(texelFetch(scene, at, 0).rgb, BRIGHT);
}

void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    ivec2 last = ivec2(p.size) - 1;
    vec3 was = texelFetch(scene, at, 0).rgb;
    float stored = texelFetch(depth, at, 0).x;
    float away = away_of(stored);

    // The nearest four, by how near and whether they are as far away.
    ivec2 half_last = ivec2((p.size + 1) / 2) - 1;
    vec2 from = (vec2(at) - 0.5) / 2.0;
    ivec2 first = ivec2(floor(from));
    vec2 part = from - vec2(first);
    vec4 glows = vec4(0.0);
    float weights = 1e-6;
    float through = 0.0;
    vec3 rounded = vec3(0.0);
    float heaviest = 0.0;
    uint lamp_at = 0u;
    for (int i = 0; i < 4; i++) {
        ivec2 step = ivec2(i & 1, i >> 1);
        ivec2 beside = clamp(first + step, ivec2(0), half_last);
        vec2 near = mix(1.0 - part, part, vec2(step));
        float there = away_of(texelFetch(small, beside, 0).x);
        float weight = near.x * near.y * max(1.0 - abs(there - away) / (0.03 * away + 0.1), 1e-3);
        uint told = imageLoad(brightest, beside).x;
        glows += imageLoad(glow, beside) * weight;
        through += float(told >> 16) / 65535.0 * weight;
        weights += weight;
        rounded += told == 0u ? vec3(0.0) : imageLoad(facing, beside).xyz * weight;
        if (weight > heaviest) {
            heaviest = weight;
            lamp_at = told & 65535u;
        }
    }
    glows /= weights;
    through /= weights;

    // Kept as the square root of its light.
    vec3 lit = was * was;
    float left = p.strength.z * (1.0 - smoothstep(FADES, GONE, away));
    if (lamp_at != 0u && left > 0.0) {
        vec3 here = place(at);
        float grain = GRAIN / away * lens().y * 0.5 * float(p.size.y);
        int far = int(clamp(round(grain), 1.0, 8.0));
        ivec2 right = min(at + ivec2(far, 0), last);
        ivec2 left_of = max(at - ivec2(far, 0), ivec2(0));
        ivec2 above = max(at - ivec2(0, far), ivec2(0));
        ivec2 below = min(at + ivec2(0, far), last);
        vec3 across = place(right) - here;
        vec3 back = here - place(left_of);
        vec3 up = place(above) - here;
        vec3 down = here - place(below);
        // An edge is no unevenness.
        float same = 0.02 * away + 0.05;
        bool even = max(max(length(across), length(back)), max(length(up), length(down))) < same;
        across = dot(across, across) < dot(back, back) ? across : back;
        up = dot(up, up) < dot(down, down) ? up : down;
        vec3 normal = normalize(cross(across, up));
        // By how its own face is turned the slope is laid out, by the round one it is lit.
        rounded = dot(rounded, normal) > 0.0 ? normalize(rounded) : normal;
        vec3 uneven = rounded;
        // How far what is seen is from one smooth surface: all of it at an edge.
        float broken = 1.0;
        if (even) {
            float middle = height(at);
            vec4 around = vec4(height(right), height(left_of), height(above), height(below));
            // Over five, so that no single texel sparkles.
            float mean = max((middle + dot(around, vec4(1.0))) / 5.0, DARKEST);
            // What goes up and down again at once is noise, as in hair, and no slope.
            float noise = (abs(around.x + around.y - 2.0 * middle) + abs(around.z + around.w - 2.0 * middle)) / mean;
            float calm = 1.0 / (1.0 + 16.0 * noise * noise);
            broken = 1.0 - calm;
            vec2 rise = vec2(around.x - around.y, around.z - around.w) / (2.0 * mean) * RELIEF * min(grain, 1.0) * calm;
            vec3 a = cross(up, normal);
            vec3 b = cross(normal, across);
            float turned = max(dot(across, a), 1e-8);
            // No steeper than one up for each along.
            vec3 slope = (a * rise.x + b * rise.y) / turned;
            uneven = normalize(rounded - slope / max(length(slope), 1.0));
        }
        Lamp lamp = lamps[lamp_at - 1u];
        vec3 world = here + eye();
        float flat_light = brightness(lamp, world, rounded);
        float light = brightness(lamp, world, uneven);
        // What of the light here is that lamp's falls as the surface goes.
        lit *= 1.0 + left * glows.a * (clamp(light / max(flat_light, 1e-4), 0.3, 1.7) - 1.0);

        vec3 to = normalize(vec3(lamp.x, lamp.y, lamp.z) - world);
        vec3 half_way = normalize(to - normalize(here));
        float facing = max(dot(uneven, half_way), 1e-3);
        float met = max(dot(to, half_way), 0.0);
        // As Roblox's own, but duller where many slopes are in one pixel (Tokuyoshi and
        // Kaplanyan 2019), or they would flicker.
        float rough = ROUGH * ROUGH * ROUGH * ROUGH + 0.18 * broken;
        float spread = (facing * rough - facing) * facing + 1.0;
        float gleam = (rough * rough + rough) / (spread * spread * (met * 3.0 + 0.5) * (facing * 0.75 + 0.25));
        float glancing = 1.0 - met;
        float reflects = REFLECTS + (1.0 - REFLECTS) * glancing * glancing * glancing * glancing * glancing;
        float fog = clamp(exp2(globals[18].z * length(here) + globals[18].x) - globals[18].w, 0.0, 1.0);
        lit += vec3(lamp.red, lamp.green, lamp.blue) * (min(light, 1.0) * gleam * reflects * through * left * fog * globals[20].y);
    }
    // The glow fills what is dark, but never past what a light is.
    lit += glows.rgb * globals[20].y;
    color = vec4(sqrt(clamp(lit, 0.0, 1.0)), 1.0);
}
