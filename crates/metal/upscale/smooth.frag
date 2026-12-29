#version 450
#extension GL_EXT_samplerless_texture_functions : require
// ROSEMARY_SMOOTH_EDGES: a scene with the stairs along the edges of what is in it evened
// out: how far a pixel is from either end of its stair tells how much of the other side
// it would have shown. What is drawn on a surface is no edge, and stays as sharp.

layout(binding = 0) uniform texture2D depth;
layout(binding = 4) uniform texture2D scene;
layout(location = 0) out vec4 color;

layout(push_constant) uniform Params {
    // The last is how strong.
    vec4 lens;
    uvec2 size;
    uint stage;
} p;

// What differs less than this, or than this part of the brighter, shows no stairs.
const float LEAST = 0.03;
const float PART = 0.1;
// Pixels each way a stair's end is looked for.
const int FARTHEST = 24;
// How much of itself a surface's depth bends by at an edge. A flat one's does not at
// all: what is kept is one over how far away it is, which is even across the picture.
const float BENDS = 2e-4;

ivec2 inside(ivec2 at) {
    return clamp(at, ivec2(0), ivec2(p.size) - 1);
}

float bright(ivec2 at) {
    return dot(texelFetch(scene, inside(at), 0).rgb, vec3(0.299, 0.587, 0.114));
}

float stored(ivec2 at) {
    return texelFetch(depth, at, 0).x;
}

bool bends(ivec2 at, ivec2 step) {
    // Past the picture's edge there is nothing to tell by.
    if (at - step != inside(at - step) || at + step != inside(at + step)) {
        return false;
    }
    float here = stored(at);
    float before = stored(at - step);
    float after = stored(at + step);
    return abs(before + after - 2.0 * here) > BENDS * max(here, max(before, after));
}

void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    float here = bright(at);
    float up = bright(at - ivec2(0, 1));
    float down = bright(at + ivec2(0, 1));
    float left = bright(at - ivec2(1, 0));
    float right = bright(at + ivec2(1, 0));
    float most = max(here, max(max(up, down), max(left, right)));
    float least = min(here, min(min(up, down), min(left, right)));
    if (most - least < max(LEAST, PART * most)) {
        discard;
    }
    if (!bends(at, ivec2(1, 0)) && !bends(at, ivec2(0, 1))) {
        discard;
    }
    float up_left = bright(at + ivec2(-1, -1));
    float up_right = bright(at + ivec2(1, -1));
    float down_left = bright(at + ivec2(-1, 1));
    float down_right = bright(at + ivec2(1, 1));
    float rows = abs(up_left + down_left - 2.0 * left) + 2.0 * abs(up + down - 2.0 * here) + abs(up_right + down_right - 2.0 * right);
    float columns = abs(up_left + up_right - 2.0 * up) + 2.0 * abs(left + right - 2.0 * here) + abs(down_left + down_right - 2.0 * down);
    bool flat_edge = rows >= columns;
    ivec2 along = flat_edge ? ivec2(1, 0) : ivec2(0, 1);
    ivec2 across = flat_edge ? ivec2(0, 1) : ivec2(1, 0);
    float before = flat_edge ? up : left;
    float after = flat_edge ? down : right;
    if (abs(before - here) > abs(after - here)) {
        across = -across;
        after = before;
    }
    // The edge runs between this pixel and the one across; its middle, and where it ends.
    float middle = (here + after) * 0.5;
    float enough = abs(after - here) * 0.25;
    float ends[2];
    int far[2];
    for (int side = 0; side < 2; side++) {
        ivec2 step = side == 0 ? -along : along;
        for (far[side] = 1; far[side] < FARTHEST; far[side]++) {
            ivec2 there = at + step * far[side];
            ends[side] = (bright(there) + bright(there + across)) * 0.5 - middle;
            if (abs(ends[side]) >= enough) {
                break;
            }
        }
    }
    int nearer = far[0] < far[1] ? 0 : 1;
    // Only where the other side comes over to this one at that end.
    if (far[nearer] == FARTHEST || (ends[nearer] < 0.0) == (here < middle)) {
        discard;
    }
    float covered = 0.5 - (float(far[nearer]) - 0.5) / float(far[0] + far[1] - 1);
    color = mix(texelFetch(scene, at, 0), texelFetch(scene, inside(at + across), 0), covered * p.lens.w);
}
