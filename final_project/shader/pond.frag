#version 330 core

in vec3 worldPosition;
in float edge;

uniform vec3 lightDirection;   // unit vector from the scene towards the moon
uniform vec3 lightIntensity;
uniform float time;

// ---- Ray traced reflection (the CPU ray tracer in final_project.cpp) ----
uniform float rtStrength;          // 1 when a ray traced image exists, 0 = use the stand-in below
uniform mat4  rtViewProj;          // the camera that image was traced with
uniform float rtDebug;             // 1 = show the raw ray traced image (V key), magenta where there is none
uniform sampler2D rtReflection;    // rgb = HDR reflection x coverage, a = coverage
const float REFLECTIVITY = 0.55;   // how much of the water colour is the mirror (the same constant on the CPU side)

// Look up the reflection of a point on the water. The image is a few frames old, so the point is projected with the
// camera that was used to trace it. valid is 0 if the point was not in that image.
vec3 rayTracedReflection(vec3 worldPos, out float valid) {
	valid = 0.0;
	vec4 c = rtViewProj * vec4(worldPos, 1.0);
	if (rtStrength < 0.5 || c.w <= 0.0) return vec3(0.0);
	// The image is a few frames old, so when the camera turns the edge of the screen can be outside of it. Instead of
	// stopping there (a visible hard edge in the water), the lookup is clamped to the nearest edge pixel: the
	// reflection changes smoothly, so repeating the edge looks right for the few frames it is needed.
	vec2 uv = clamp(c.xy / c.w * 0.5 + 0.5, vec2(0.0), vec2(1.0));
	vec4 s = texture(rtReflection, uv);
	if (s.a < 0.05) return vec3(0.0);
	valid = 1.0;
	return s.rgb / s.a;
}

// ---- Fog (same as the other shaders) ----
uniform vec3  cameraPos;
uniform vec3  fogColor;
uniform float fogStart;
uniform float fogEnd;
uniform float mistAmount;
uniform float mistFalloff;

// fogColor and the water tint are display colours. This is the HDR value that the final
// composite maps back to exactly that colour.
vec3 toHDR(vec3 displayColour) {
	vec3 l = min(pow(displayColour, vec3(2.2)), vec3(0.95));
	return l / (vec3(1.0) - l);
}

vec3 applyFog(vec3 colour, vec3 worldPos) {
	float d = distance(worldPos, cameraPos);
	float t = clamp((d - fogStart) / (fogEnd - fogStart), 0.0, 1.0);
	float f = t * t * (3.0 - 2.0 * t);
	float mist = mistAmount * exp(-max(worldPos.y, 0.0) * mistFalloff) * clamp(d / fogEnd, 0.0, 1.0);
	return mix(colour, toHDR(fogColor), clamp(max(f, mist), 0.0, 1.0));
}

// HDR output (see bloom_final.frag): the scene, and the parts of it that are brighter than the threshold
layout(location = 0) out vec4 FragColor;
layout(location = 1) out vec4 BrightColor;
const float BLOOM_THRESHOLD = 2.0;

void main() {
	// The water is perfectly flat (no ripples), so its normal is straight up: the mirror is just
	// the scene turned upside down. The ray tracer uses the same normal.

	// Water colour: deep and dark in the middle, muddy green in the shallows near the bank
	vec3 deep    = vec3(0.004, 0.012, 0.020);
	vec3 shallow = vec3(0.020, 0.030, 0.018);
	vec3 base    = mix(deep, shallow, smoothstep(0.55, 1.0, edge));
	vec3 water   = pow(base, vec3(1.0 / 2.2));                    // to display space

	// Mirror. With the ray tracer on, the reflection is the real thing: the sky, the trees, the rocks, the stags and
	// the lanterns, traced on the CPU. Without it (T key, or before the first image is ready) it is a stand-in:
	// a sky tint blended in with a constant reflectivity.
	float valid;
	vec3 reflection = rayTracedReflection(worldPosition, valid);
	vec3 colour;
	if (valid > 0.5) {
		colour = mix(toHDR(water), reflection, REFLECTIVITY);
	} else {
		// Same blend as above with the horizon colour as the mirror, so there is no visible step between the two
		colour = mix(toHDR(water), toHDR(fogColor), REFLECTIVITY);
	}

	if (rtDebug > 0.5) colour = (valid > 0.5) ? reflection : vec3(4.0, 0.0, 4.0);
	else colour = applyFog(colour, worldPosition);

	// Soft shoreline: fade the water out towards the rim so it does not look like a stain
	float alpha = 1.0 - smoothstep(0.82, 1.0, edge);
	float brightness = dot(colour, vec3(0.2126, 0.7152, 0.0722));      // Rec. 709 luminance
	FragColor = vec4(colour, alpha);
	BrightColor = (brightness > BLOOM_THRESHOLD) ? vec4(colour, alpha) : vec4(0.0, 0.0, 0.0, alpha);
}