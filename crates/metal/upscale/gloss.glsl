// What src/gloss.rs has Roblox's shaders say of the surface nearest at each pixel: how near
// that is, then how rough, then how much it reflects.
layout(binding = GLOSS, std430) readonly buffer Gloss {
    uint gloss[];
};

// What water says instead, which is seen to by water.frag.
const uint WATER = 63u;

// How rough, and how much it reflects straight on, where that is of what is at this depth.
// What says nothing is as rough as can be.
// shortcut: nor does what is outside the 4096 by 2304 kept, make it larger for wider screens.
vec2 gloss_at(ivec2 pixel, float stored) {
    if (any(greaterThanEqual(pixel, ivec2(4096, 2304)))) {
        return vec2(1.0, 0.0);
    }
    uint told = gloss[uint(pixel.y) * 4096u + uint(pixel.x)];
    int off = int(told >> 12) - int(floatBitsToUint(stored) >> 10);
    return abs(off) > 2 || (told & 4095u) == WATER ? vec2(1.0, 0.0) : vec2(float((told >> 6) & 63u), float(told & 63u)) / 63.0;
}

// Rougher than the first of these a surface shows ever less, and past the other nothing.
const float DULLER = 0.45;
const float DULL = 0.7;
