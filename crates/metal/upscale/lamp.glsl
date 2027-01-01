// What lamps.comp and shine.frag know of a frame: the constants and lamps Roblox gives
// its own shaders.

struct Lamp {
    float x, y, z;
    float reach;
    float red, green, blue;
    // Less than nothing if it has none.
    int shadow;
    float towards_x, towards_y, towards_z;
    float cone;
    vec4 across;
    vec4 up;
};
layout(binding = 5, std430) readonly buffer Frame {
    // By sixteen bytes.
    vec4 globals[62];
    Lamp lamps[];
};

layout(push_constant) uniform Params {
    // How strong: shadows of lamps and of the sun, shine, and the glow of lamps.
    vec4 strength;
    uvec2 size;
    // And that of the light surfaces give one another; and which part of bounce.comp.
    float bounce;
    uint stage;
} p;

// How many times as bright the light surfaces give one another makes a part at most, and
// how much of what lit it stays where something is in the way: Roblox may have it in
// shadow already.
const float MOST_LIT = 12.0;
const float LEAST_LEFT = 0.4;

const vec3 BRIGHT = vec3(0.2126, 0.7152, 0.0722);

// The camera, from the constants: a frame that is drawn again is by a newer one.
vec3 eye() {
    return globals[11].xyz;
}

// Across and up at a distance of one.
vec2 lens() {
    return vec2(length(globals[0].xyz), length(globals[1].xyz));
}

// Its depth ends somewhere, by a little for each stud: far from the middle of the world
// that is much of what is in the last of that row.
float ends() {
    return dot(globals[2].xyz, globals[3].xyz);
}

float near_plane() {
    return dot(globals[2], vec4(eye(), 1.0));
}

float away_of(float stored) {
    return stored > 0.0 ? near_plane() / max(stored - ends(), 1e-7) : 6e4;
}

// The way seen at `pixel`, one away along the view.
vec3 ray(vec2 pixel) {
    vec2 ndc = pixel / vec2(p.size) * vec2(2.0, -2.0) + vec2(-1.0, 1.0);
    vec2 beside = ndc / lens();
    return globals[8].xyz * beside.x + globals[9].xyz * beside.y - globals[10].xyz;
}

// Where `at`, from the camera, is in the picture; how far away, last.
vec3 seen(vec3 at) {
    float away = -dot(at, globals[10].xyz);
    return vec3(vec2(dot(at, globals[8].xyz), dot(at, globals[9].xyz)) * lens() / max(away, 1e-3), away);
}

// Where rays have it, which go through the picture.
vec3 in_picture(vec4 at) {
    return vec3(dot(at, globals[0]), dot(at, globals[1]), dot(at, globals[3]));
}

// Where Roblox goes over to lighting by the light of each four studs instead.
float lit_by_lamps(vec3 here) {
    return 1.0 - clamp((distance(here, eye()) - globals[51].w) * globals[52].y, 0.0, 1.0);
}

// How bright `lamp` makes a surface, as Roblox has it.
float brightness(Lamp lamp, vec3 here, vec3 normal) {
    vec3 at = vec3(lamp.x, lamp.y, lamp.z);
    vec3 from = here - at;
    vec3 to = at - here + clamp(dot(from, lamp.across.xyz), -lamp.across.w, lamp.across.w) * lamp.across.xyz
        + clamp(dot(from, lamp.up.xyz), -lamp.up.w, lamp.up.w) * lamp.up.xyz;
    float square = max(dot(to, to), 1e-6);
    float inverse = inversesqrt(square);
    if (inverse > 1000.0) {
        return 0.0;
    }
    vec3 way = to * inverse;
    float outer = floor(lamp.reach) * 0.001;
    float inner = fract(lamp.reach) * outer;
    float past = clamp(inverse * square, inner, outer) - inner;
    float part = past / max(outer - inner, 1e-6);
    vec3 off = vec3(lamp.towards_x, lamp.towards_y, lamp.towards_z) + way;
    float cone = clamp(1.0 - lamp.cone * dot(off, off), 0.0, 1.0);
    float facing = clamp(sqrt(lamp.across.w * lamp.up.w) * inverse + dot(way, normal), 0.0, 1.0);
    float fade = part * part * (part * 2.0 - 3.0) + 1.0;
    return cone * cone * fade * 110.0 * facing / (past * past + 110.0);
}
