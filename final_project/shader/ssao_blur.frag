#version 330 core

// Blur of the raw SSAO: a plain average over 4x4 texels, the size of the noise tile, which removes the noise pattern
in vec2 uv;
out float FragColor;

uniform sampler2D ssaoInput;

void main()
{
	vec2 texelSize = 1.0 / vec2(textureSize(ssaoInput, 0));
	float result = 0.0;
	for (int x = -2; x < 2; ++x) {
		for (int y = -2; y < 2; ++y) {
			result += texture(ssaoInput, uv + vec2(float(x), float(y)) * texelSize).r;
		}
	}
	FragColor = result / 16.0;
}
