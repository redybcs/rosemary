#version 460
#extension GL_EXT_samplerless_texture_functions : require
// ROSEMARY_MOTION_BLUR: a scene with what moved in it by itself drawn out along its way, as
// a camera that is open for a while sees it.

layout(binding = 0) uniform texture2D scene;
// How far each pixel moved in the picture since the one before, and how far it would have
// by the camera alone.
layout(binding = 1) uniform texture2D motion;
layout(binding = 2) uniform texture2D depth;
layout(binding = 3, std430) readonly buffer Moved {
    // See camera_motion.comp.
    vec4 cameras[11];
    uvec4 count;
};
layout(push_constant) uniform Params {
    uvec2 size;
    float strength;
} p;
layout(location = 0) out vec4 color;

// Seconds it is open for at most, and pixels anything is drawn out by.
const float OPEN = 1.0 / 48.0;
const float FARTHEST = 64.0;
const int STEPS = 16;
// How far about a pixel is looked for what goes over it, and in how many steps.
const int LOOKED = 3;

ivec2 within(vec2 at) {
    return clamp(ivec2(at), ivec2(0), ivec2(p.size) - 1);
}

// How far what is here is drawn out. What only the camera moved is not, nor what stands
// still in the picture as the camera follows it.
vec2 drawn_out(ivec2 at) {
    float seconds = uintBitsToFloat(count.y);
    vec4 told = texelFetch(motion, at, 0);
    float seen = length(told.xy);
    float by_itself = length(told.xy - told.zw);
    if (seconds <= 0.0 || seen < 0.05 || by_itself < 0.05) {
        return vec2(0.0);
    }
    float far = min(min(seen, by_itself) * OPEN * p.strength / seconds, FARTHEST);
    return told.xy / seen * far;
}

void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    vec2 way = vec2(0.0);
    for (int y = -LOOKED; y <= LOOKED; y++) {
        for (int x = -LOOKED; x <= LOOKED; x++) {
            vec2 other = drawn_out(within(vec2(at) + vec2(x, y) * FARTHEST * 0.5 / float(LOOKED)));
            way = dot(other, other) > dot(way, way) ? other : way;
        }
    }
    float far = length(way);
    if (far < 1.0) {
        discard;
    }
    float here = texelFetch(depth, at, 0).x;
    float turn = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    vec3 sum = vec3(0.0);
    float covered = 0.0;
    for (int i = 0; i < STEPS; i++) {
        float off = (float(i) + turn) / float(STEPS) - 0.5;
        ivec2 from = within(vec2(at) + 0.5 + way * off);
        // It went over here, and not behind what is.
        bool reaches = length(drawn_out(from)) * 0.5 >= abs(off) * far - 0.5;
        if (reaches && length(drawn_out(from)) >= 1.0 && texelFetch(depth, from, 0).x >= here * 0.95) {
            // Kept as the square root of its light.
            vec3 kept = texelFetch(scene, from, 0).rgb;
            sum += kept * kept;
            covered += 1.0;
        }
    }
    if (covered == 0.0) {
        discard;
    }
    vec3 was = texelFetch(scene, at, 0).rgb;
    color = vec4(sqrt(mix(was * was, sum / covered, covered / float(STEPS))), 1.0);
}
