#version 330 core

// Final composite: scene + blurred bright parts, then tone mapping and gamma. This is the only place
// in the project where HDR becomes a display colour.
in vec2 uv;
out vec4 FragColor;

uniform sampler2D scene;        // texture unit 0: the HDR scene
uniform sampler2D bloomBlur;    // texture unit 1: the blurred bright parts
uniform float exposure;
uniform float bloomStrength;    // 0 = bloom off

void main()
{
	vec3 hdr   = texture(scene, uv).rgb;
	vec3 bloom = texture(bloomBlur, uv).rgb;
	hdr += bloom * bloomStrength;               // additive blending, before tone mapping

	vec3 mapped = hdr * exposure;
	mapped = mapped / (mapped + vec3(1.0));     // Reinhard tone map, the same curve the lit shaders used before
	mapped = pow(mapped, vec3(1.0 / 2.2));      // gamma
	FragColor = vec4(mapped, 1.0);
}
