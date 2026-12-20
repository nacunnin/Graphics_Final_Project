#version 330 core

in vec3 worldPosition;
in vec3 worldNormal;
in vec4 lightSpacePos;
in vec2 uv;

uniform vec3 objectColor;          // extra tint, (1,1,1) = none

uniform sampler2D textureSampler;  // texture unit 1 (glTF base colour)
uniform vec4 baseColorFactor;      // glTF material baseColorFactor
uniform float alphaCutoff;         // > 0 for MASK/BLEND materials

uniform sampler2D shadowMap;
uniform vec3 lightDirection;   // unit vector from the scene towards the moon
uniform vec3 lightIntensity;

// Must match depthNear / depthFar in final_project.cpp
const float DEPTH_NEAR = 1.0;
const float DEPTH_FAR  = 3600.0;

// The shadow map is orthographic, so its depth is already linear: map 0..1 back to world units
// along the light direction. DEPTH_NEAR / DEPTH_FAR match depthNear / depthFar in final_project.cpp.
float linearDepth(float d) {
	return DEPTH_NEAR + d * (DEPTH_FAR - DEPTH_NEAR);
}

// 3x3 PCF. Compares in linear (world-unit) depth so the bias means the same thing near and far.
float shadowVisibility(vec4 lightSpacePos, float ndl) {
	vec3 p = lightSpacePos.xyz / lightSpacePos.w;
	p = p * 0.5 + 0.5;
	if (p.z > 1.0 || p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0) return 1.0;

	float receiver = linearDepth(p.z);
	float bias = mix(8.0, 2.0, ndl);          // world units, larger at grazing angles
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

vec3 shade(vec3 albedo, vec3 N, vec3 worldPos, vec4 lightSpacePos) {
	vec3 L = lightDirection;                              // parallel moonlight
	float ndl = max(dot(N, L), 0.0);

	vec3 radiance = lightIntensity;                       // the moon is so far away that its light does not fall off
	vec3 ambient  = vec3(0.04, 0.05, 0.08);               // dim cool fill so shadows are not black
	vec3 colour   = albedo * (ambient + radiance * ndl * shadowVisibility(lightSpacePos, ndl));

	colour = colour / (colour + vec3(1.0));               // Reinhard tone map
	return pow(colour, vec3(1.0 / 2.2));                  // gamma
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

void main() {
	vec4 texColor = texture(textureSampler, uv) * baseColorFactor;   // sRGB texture: already linear
	if (texColor.a < alphaCutoff) discard;

	vec3 N = normalize(worldNormal);
	if (!gl_FrontFacing) N = -N;

	finalColor = shade(texColor.rgb * objectColor, N, worldPosition, lightSpacePos);
	finalColor = applyFog(finalColor, worldPosition);
}