#version 330 core

in vec3 color;
in vec3 worldPosition;
in vec4 lightSpacePos;

uniform sampler2D shadowMap;
uniform vec3 lightDirection;   // unit vector from the scene towards the moon
uniform vec3 lightIntensity;

uniform sampler2D groundTexture;   // texture unit 1
uniform float texScale;           // world units per texture repeat

// ---- HDR output (bloom). Colours here are linear and may be above 1.0. Tone mapping and gamma
// happen once, in bloom_final.frag, after the bloom has been added. ----
layout(location = 0) out vec4 FragColor;     // the scene
layout(location = 1) out vec4 BrightColor;   // the same colour where it is brighter than the threshold, else black
const float BLOOM_THRESHOLD = 2.0;           // luminance above this glows

void writeColour(vec3 colour, float alpha) {
	FragColor = vec4(colour, alpha);
	float brightness = dot(colour, vec3(0.2126, 0.7152, 0.0722));      // Rec. 709 luminance
	BrightColor = (brightness > BLOOM_THRESHOLD) ? vec4(colour, alpha) : vec4(0.0, 0.0, 0.0, alpha);
}

// fogColor is a display colour (picked from the sky PNG). This is the HDR value that the final
// composite maps back to exactly that colour, so the fog still matches the sky.
vec3 toHDR(vec3 displayColour) {
	vec3 l = min(pow(displayColour, vec3(2.2)), vec3(0.95));
	return l / (vec3(1.0) - l);
}

// ---- Lantern lights: point lights from the nearest lanterns (no shadows) ----
const int MAX_LANTERNS = 8;
uniform int   lanternCount;
uniform vec3  lanternPos[MAX_LANTERNS];
uniform vec3  lanternColour;      // light colour x intensity
uniform float lanternSoftness;    // distance at which the light has fallen to half
uniform float lanternRange;       // the light is zero beyond this distance

vec3 lanternLight(vec3 N, vec3 worldPos) {
	vec3 sum = vec3(0.0);
	for (int i = 0; i < lanternCount; ++i) {
		vec3 toLight = lanternPos[i] - worldPos;
		float d2 = dot(toLight, toLight);
		float ndl = max(dot(N, toLight * inversesqrt(d2 + 1e-4)), 0.0);
		float falloff = 1.0 / (1.0 + d2 / (lanternSoftness * lanternSoftness));   // about 1/d^2 far away, finite up close
		float window = clamp(1.0 - d2 / (lanternRange * lanternRange), 0.0, 1.0);  // fades to 0 at lanternRange
		sum += lanternColour * ndl * falloff * window * window;
	}
	return sum;
}

// ---- Ambient occlusion (ssao.frag): darkens the ambient light in creases and under objects ----
uniform sampler2D ssaoMap;    // texture unit 5, the blurred SSAO of the whole screen
uniform vec2  screenSize;     // size of the framebuffer in pixels
uniform float aoStrength;     // 0 = SSAO off, 1 = on

const float AO_POWER = 2.0;   // 1.0 = the occlusion exactly as computed. Higher makes creases darker.

float ambientOcclusion() {
	float ao = texture(ssaoMap, gl_FragCoord.xy / screenSize).r;
	return pow(mix(1.0, ao, aoStrength), AO_POWER);
}

const vec3 AMBIENT = vec3(0.09, 0.105, 0.16);   // dim cool fill, so shadows are not black (the AO darkens this)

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

uniform float rtShadowOnly;        // 1 = use the ray traced shadow alone (K key)

vec3 shade(vec3 albedo, vec3 N, vec3 worldPos, vec4 lightSpacePos, float rtVisibility) {
	vec3 L = lightDirection;                              // parallel moonlight
	float ndl = max(dot(N, L), 0.0);

	vec3 radiance = lightIntensity;                       // the moon is so far away that its light does not fall off
	vec3 ambient  = AMBIENT * ambientOcclusion();               // dim cool fill so shadows are not black
	// Soft shadow from the ray tracer where it has one, else the shadow map
	// The shadow map has the true outline of the real meshes, the ray tracer has the soft edges but uses simple stand-in
	// shapes. Taking the darker of the two keeps the real outline and adds the soft edges.
	float visibility = shadowVisibility(lightSpacePos, ndl);
	if (rtVisibility >= 0.0) visibility = (rtShadowOnly > 0.5) ? rtVisibility : min(visibility, rtVisibility);
	vec3 moon     = radiance * ndl * visibility;
	vec3 lanterns = lanternLight(N, worldPos);            // warm point lights, added to the moonlight
	return albedo * (ambient + moon + lanterns);          // linear HDR, see writeColour()
}

// ---- Ray traced soft shadows (the CPU ray tracer in raytracer.cpp) ----
uniform float rtStrength;          // 1 when a ray traced image exists, 0 = use the shadow map only
uniform mat4  rtViewProj;          // the camera that image was traced with
uniform vec3  rtEye;               // where that camera was
uniform sampler2D rtShadow;        // r = how much of the moon is visible, g = coverage, b = distance from the camera

// How much of the moon this ground point sees (0 = full shadow, 1 = lit), or -1 if the image does not cover it.
// The image is a few frames old, so the point is projected with the camera that was used to trace it. The stored
// distance tells whether that pixel was the same ground point (and not something that was in front of it).
float rayTracedShadow(vec3 worldPos) {
	vec4 c = rtViewProj * vec4(worldPos, 1.0);
	if (rtStrength < 0.5 || c.w <= 0.0) return -1.0;
	vec2 uv = c.xy / c.w * 0.5 + 0.5;
	if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) return -1.0;
	vec3 s = texture(rtShadow, uv).rgb;
	if (s.g < 0.5) return -1.0;
	float expected = distance(worldPos, rtEye);
	if (abs(s.b - expected) > 0.05 * expected + 2.0) return -1.0;
	return clamp(s.r, 0.0, 1.0);
}

// ---- Fog: fade towards fogColor with distance from the camera, plus a low mist layer ----
uniform vec3  cameraPos;
uniform vec3  fogColor;
uniform float fogStart;      // distance where the fade begins
uniform float fogEnd;        // distance where it is fully opaque (keep <= (R - 1) * cellSize)
uniform float mistAmount;    // 0 = no low mist
uniform float mistFalloff;   // larger = thinner mist layer

float fogAmount(vec3 worldPos) {
	float d = distance(worldPos, cameraPos);
	float t = clamp((d - fogStart) / (fogEnd - fogStart), 0.0, 1.0);
	float f = t * t * (3.0 - 2.0 * t);                                   // smooth S-curve gradient

	// Mist hugs the ground and thins with height. The distance fog above is a floor
	// (max), so tall objects still reach 100% fog at fogEnd and nothing pops in.
	float mist = mistAmount * exp(-max(worldPos.y, 0.0) * mistFalloff) * clamp(d / fogEnd, 0.0, 1.0);

	return clamp(max(f, mist), 0.0, 1.0);
}

vec3 applyFog(vec3 colour, vec3 worldPos) {
	return mix(colour, toHDR(fogColor), fogAmount(worldPos));
}

void main() {
	// UVs come from the world position, so the texture stays fixed in the world while the quad
	// follows the camera, and it tiles forever. The vertex colour is no longer used.
	vec3 albedo = texture(groundTexture, worldPosition.xz / texScale).rgb;

	// The ground is a flat plane facing +Y
	vec3 colour = shade(albedo, vec3(0.0, 1.0, 0.0), worldPosition, lightSpacePos, rayTracedShadow(worldPosition));
	writeColour(applyFog(colour, worldPosition), 1.0);
}