#version 330 core

in vec3 color;

in vec2 uv;
in vec3 dir;

uniform sampler2D textureSampler;
uniform vec3 fogColor;

// HDR output, see bloom_final.frag. The sky never glows, so its bright output is black.
layout(location = 0) out vec4 FragColor;
layout(location = 1) out vec4 BrightColor;

// The sky PNG and fogColor are display colours. This is the HDR value that the final composite
// maps back to exactly that colour, so the sky looks the same as the PNG.
vec3 toHDR(vec3 displayColour) {
	vec3 l = min(pow(displayColour, vec3(2.2)), vec3(0.95));
	return l / (vec3(1.0) - l);
}

void main()
{
	// finalColor = color;

	vec3 sky = texture(textureSampler, uv).rgb;

	// 0 at the horizon, 1 straight up. The sky fades into fogColor over the lowest ~17 degrees.
	float h = normalize(dir).y;
	vec3 display = mix(fogColor, sky, smoothstep(0.0, 0.3, h));
	FragColor = vec4(toHDR(display), 1.0);
	BrightColor = vec4(0.0, 0.0, 0.0, 1.0);
}
