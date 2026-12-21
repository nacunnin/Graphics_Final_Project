#version 330 core

// Screen-space ambient occlusion (LearnOpenGL, Advanced Lighting / SSAO).
// For every pixel, sample points in a hemisphere above the surface and count how many of them are
// inside geometry (hidden behind what the camera sees there). 1 = open, 0 = fully enclosed.
in vec2 uv;
out float FragColor;

uniform sampler2D gPosition;    // view-space position
uniform sampler2D gNormal;      // view-space normal
uniform sampler2D texNoise;     // 4x4 random rotations, tiled over the screen

const int KERNEL_SIZE = 64;
uniform vec3 samples[KERNEL_SIZE];   // hemisphere samples in tangent space
uniform mat4 projection;
uniform vec2 noiseScale;             // screen size / 4
uniform float radius;                // world units
uniform float bias;                  // world units

void main()
{
	vec3 fragPos = texture(gPosition, uv).xyz;
	vec3 normal  = texture(gNormal, uv).xyz;
	if (dot(normal, normal) < 0.5) { FragColor = 1.0; return; }     // sky: nothing was drawn here
	normal = normalize(normal);
	vec3 randomVec = normalize(texture(texNoise, uv * noiseScale).xyz);

	// Gram-Schmidt: a tangent frame around the normal, turned by the random vector so the
	// pattern of samples is different for neighbouring pixels (the blur removes the noise again)
	vec3 tangent   = normalize(randomVec - normal * dot(randomVec, normal));
	vec3 bitangent = cross(normal, tangent);
	mat3 TBN       = mat3(tangent, bitangent, normal);

	float occlusion = 0.0;
	for (int i = 0; i < KERNEL_SIZE; ++i)
	{
		vec3 samplePos = fragPos + (TBN * samples[i]) * radius;     // sample point, view space

		// Where does that point land on the screen?
		vec4 offset = projection * vec4(samplePos, 1.0);
		offset.xyz /= offset.w;
		offset.xyz = offset.xyz * 0.5 + 0.5;

		// What is actually visible there? (view space looks down -z, so "nearer" means larger z)
		float sampleDepth = texture(gPosition, offset.xy).z;

		// If the visible surface is in front of the sample point, the sample is hidden: occluded.
		// The range check ignores surfaces far in front of this pixel (a tree trunk in front of distant ground).
		float rangeCheck = smoothstep(0.0, 1.0, radius / abs(fragPos.z - sampleDepth));
		occlusion += (sampleDepth >= samplePos.z + bias ? 1.0 : 0.0) * rangeCheck;
	}
	FragColor = 1.0 - occlusion / float(KERNEL_SIZE);
}
