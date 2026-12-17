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
uniform vec3 lightPosition;
uniform vec3 lightIntensity;

// Must match depthNear / depthFar in final_project.cpp
const float DEPTH_NEAR = 1.0;
const float DEPTH_FAR  = 1000.0;

float linearDepth(float d) {
	float z = d * 2.0 - 1.0;
	return 2.0 * DEPTH_NEAR * DEPTH_FAR / (DEPTH_FAR + DEPTH_NEAR - z * (DEPTH_FAR - DEPTH_NEAR));
}

// 3x3 PCF. Compares in linear (world-unit) depth so the bias means the same thing near and far.
float shadowVisibility(vec4 lightSpacePos, float ndl) {
	vec3 p = lightSpacePos.xyz / lightSpacePos.w;
	p = p * 0.5 + 0.5;
	if (p.z > 1.0 || p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0) return 1.0;

	float receiver = linearDepth(p.z);
	float bias = mix(3.0, 0.75, ndl);          // world units, larger at grazing angles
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
	vec3 L = lightPosition - worldPos;
	float dist2 = dot(L, L);
	L = normalize(L);
	float ndl = max(dot(N, L), 0.0);

	vec3 radiance = lightIntensity / dist2;               // inverse-square falloff
	vec3 ambient  = vec3(0.04, 0.05, 0.08);               // dim cool fill so shadows are not black
	vec3 colour   = albedo * (ambient + radiance * ndl * shadowVisibility(lightSpacePos, ndl));

	colour = colour / (colour + vec3(1.0));               // Reinhard tone map
	return pow(colour, vec3(1.0 / 2.2));                  // gamma
}

out vec3 finalColor;

void main() {
	vec4 texColor = texture(textureSampler, uv) * baseColorFactor;   // sRGB texture: already linear
	if (texColor.a < alphaCutoff) discard;

	vec3 N = normalize(worldNormal);
	if (!gl_FrontFacing) N = -N;

	finalColor = shade(texColor.rgb * objectColor, N, worldPosition, lightSpacePos);
}