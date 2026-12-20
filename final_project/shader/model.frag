#version 330 core

in vec3 worldPosition;
in vec3 worldNormal;
in vec4 shadowPosition;
in vec2 uv;

uniform sampler2D shadowMap;       // texture unit 0
uniform sampler2D textureSampler;  // texture unit 1 (glTF base colour)

uniform vec3 lightDirection;   // unit vector from the scene towards the moon
uniform vec3 lightIntensity;
uniform vec3 objectColor;          // extra tint, (1,1,1) = none
uniform vec4 baseColorFactor;      // glTF material baseColorFactor
uniform float alphaCutoff;         // > 0 for MASK/BLEND materials (leaves etc.)

// Must match depthNear / depthFar in final_project.cpp
const float DEPTH_NEAR = 1.0;
const float DEPTH_FAR  = 3600.0;

// The shadow map is orthographic, so its depth is already linear: map 0..1 back to world units
// along the light direction. DEPTH_NEAR / DEPTH_FAR match depthNear / depthFar in final_project.cpp.
float linearDepth(float d) {
	return DEPTH_NEAR + d * (DEPTH_FAR - DEPTH_NEAR);
}

// 3x3 PCF, same as bot.frag
float shadowVisibility(vec4 lightSpacePos, float ndl) {
    vec3 p = lightSpacePos.xyz / lightSpacePos.w;
    p = p * 0.5 + 0.5;
    if (p.z > 1.0 || p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0) return 1.0;

    float receiver = linearDepth(p.z);
    float bias = mix(8.0, 2.0, ndl);
    vec2 texel = 1.0 / vec2(textureSize(shadowMap, 0));

    float vis = 0.0;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            float occluder = linearDepth(texture(shadowMap, p.xy + vec2(x, y) * texel).r);
            vis += (receiver - bias > occluder) ? 0.0 : 1.0;
        }
    }
    return vis / 9.0;
}

// ---- Fog: fade towards fogColor with distance from the camera, plus a low mist layer ----
uniform vec3  cameraPos;
uniform vec3  fogColor;
uniform float fogStart;      // distance where the fade begins
uniform float fogEnd;        // distance where it is fully opaque (keep <= (R - 1) * cellSize)
uniform float mistAmount;    // 0 = no low mist
uniform float mistFalloff;   // larger = thinner mist layer

vec3 applyFog(vec3 colour, vec3 worldPos) {
	float d = distance(worldPos, cameraPos);
	float t = clamp((d - fogStart) / (fogEnd - fogStart), 0.0, 1.0);
	float f = t * t * (3.0 - 2.0 * t);                                   // smooth S-curve gradient

	// Mist hugs the ground and thins with height. The distance fog above is a floor
	// (max), so tall objects still reach 100% fog at fogEnd and nothing pops in.
	float mist = mistAmount * exp(-max(worldPos.y, 0.0) * mistFalloff) * clamp(d / fogEnd, 0.0, 1.0);

	return mix(colour, fogColor, clamp(max(f, mist), 0.0, 1.0));
}

out vec3 finalColor;

void main()
{
    // Texture is sRGB, so this sample is already linear
    vec4 texColor = texture(textureSampler, uv) * baseColorFactor;

    // Alpha cut-out (pine needles, etc.)
    if (texColor.a < alphaCutoff) discard;

    vec3 albedo = texColor.rgb * objectColor;

    vec3 L = lightDirection;                           // parallel moonlight

    vec3 N = normalize(worldNormal);
    if (!gl_FrontFacing) N = -N;           // double-sided materials: light the back face correctly
    float ndl = max(dot(N, L), 0.0);

    vec3 radiance = lightIntensity;                    // the moon is so far away that its light does not fall off
    vec3 ambient  = vec3(0.04, 0.05, 0.08);            // dim cool fill so shadows are not black
    vec3 colour   = albedo * (ambient + radiance * ndl * shadowVisibility(shadowPosition, ndl));

    colour = colour / (colour + vec3(1.0));            // Reinhard tone map
    finalColor = pow(colour, vec3(1.0 / 2.2));         // gamma
    finalColor = applyFog(finalColor, worldPosition);
}