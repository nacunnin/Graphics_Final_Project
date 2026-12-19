#version 330 core

in vec3 color;

in vec2 uv;
in vec3 dir;

uniform sampler2D textureSampler;
uniform vec3 fogColor;

out vec3 finalColor;

void main()
{
	// finalColor = color;

	vec3 sky = texture(textureSampler, uv).rgb;

	// 0 at the horizon, 1 straight up. The sky fades into fogColor over the lowest ~17 degrees.
	float h = normalize(dir).y;
	finalColor = mix(fogColor, sky, smoothstep(0.0, 0.3, h));
}