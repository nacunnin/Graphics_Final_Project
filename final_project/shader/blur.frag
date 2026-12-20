#version 330 core

// Gaussian blur in one direction. Run it horizontally then vertically, several times, to spread the
// bright parts of the scene into a glow. Two 1D passes give the same result as one 2D blur with far fewer samples.
in vec2 uv;
out vec4 FragColor;

uniform sampler2D image;
uniform bool horizontal;
uniform vec2 texelSize;      // size of one texel of the blur buffers, in uv units

// Gaussian weights for the centre texel and four texels on each side
const float weight[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);

void main()
{
	vec3 result = texture(image, uv).rgb * weight[0];
	if (horizontal) {
		for (int i = 1; i < 5; ++i) {
			result += texture(image, uv + vec2(texelSize.x * i, 0.0)).rgb * weight[i];
			result += texture(image, uv - vec2(texelSize.x * i, 0.0)).rgb * weight[i];
		}
	} else {
		for (int i = 1; i < 5; ++i) {
			result += texture(image, uv + vec2(0.0, texelSize.y * i)).rgb * weight[i];
			result += texture(image, uv - vec2(0.0, texelSize.y * i)).rgb * weight[i];
		}
	}
	FragColor = vec4(result, 1.0);
}
