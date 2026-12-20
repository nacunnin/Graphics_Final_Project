#version 330 core

in vec3 worldPosition;
in float edge;

uniform vec3 lightDirection;   // unit vector from the scene towards the moon
uniform vec3 lightIntensity;
uniform float time;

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
	// Gentle ripples: the water normal is tilted by a few moving sine waves.
	// The ray tracer should perturb its reflection normal with the same slopes.
	vec2 p = worldPosition.xz;
	float slopeX = 0.020 * cos(p.x * 0.050 + time * 0.8) + 0.015 * cos((p.x + p.y) * 0.090 - time * 1.3);
	float slopeZ = 0.020 * cos(p.y * 0.060 - time * 0.7) + 0.015 * cos((p.x + p.y) * 0.090 - time * 1.3);
	vec3 N = normalize(vec3(-slopeX, 1.0, -slopeZ));

	vec3 V = normalize(cameraPos - worldPosition);

	// Water colour: deep and dark in the middle, muddy green in the shallows near the bank
	vec3 deep    = vec3(0.004, 0.012, 0.020);
	vec3 shallow = vec3(0.020, 0.030, 0.018);
	vec3 base    = mix(deep, shallow, smoothstep(0.55, 1.0, edge));
	vec3 water   = pow(base, vec3(1.0 / 2.2));                    // to display space

	// Stand-in for a mirror: blend in a sky tint with a constant reflectivity k
	// (0 = no reflection, 1 = perfect mirror). The CPU ray tracer will replace the sky tint with
	// real reflections of the trees and the lanterns, using the same blend.
	float k      = 0.5;
	vec3 sky     = fogColor * 1.5;                                // the sky is brighter than the horizon fog
	vec3 colour  = mix(water, sky, k);

	// Glint of the moon on the surface
	vec3 L = lightDirection;
	vec3 H = normalize(L + V);
	vec3 glint = lightIntensity * pow(max(dot(N, H), 0.0), 300.0) * 3.0;

	// Everything above was worked out as a display colour, so convert it to HDR and add the glint
	// on top as real (linear) light. The brightest part of the glint is above the bloom threshold.
	colour = toHDR(colour) + glint;

	colour = applyFog(colour, worldPosition);

	// Soft shoreline: fade the water out towards the rim so it does not look like a stain
	float alpha = 1.0 - smoothstep(0.82, 1.0, edge);
	float brightness = dot(colour, vec3(0.2126, 0.7152, 0.0722));      // Rec. 709 luminance
	FragColor = vec4(colour, alpha);
	BrightColor = (brightness > BLOOM_THRESHOLD) ? vec4(colour, alpha) : vec4(0.0, 0.0, 0.0, alpha);
}
