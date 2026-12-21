#version 330 core

// SSAO geometry pass (LearnOpenGL, Advanced Lighting / SSAO). It reuses the vertex shaders of the lit
// programs, which already output the world position and normal, and writes them in VIEW space into
// the G-buffer: attachment 0 = position, attachment 1 = normal.
in vec3 worldPosition;
in vec3 worldNormal;
in vec2 uv;

uniform mat4 viewMatrix;
uniform sampler2D textureSampler;  // texture unit 1, only needed for the alpha cut-out
uniform vec4 baseColorFactor;
uniform float alphaCutoff;

layout(location = 0) out vec4 gPosition;
layout(location = 1) out vec4 gNormal;

void main()
{
	// Cut-outs (pine needles, grass) must leave holes here too, or they would cast occlusion as solid quads
	if ((texture(textureSampler, uv) * baseColorFactor).a < alphaCutoff) discard;

	vec3 N = normalize(worldNormal);
	if (!gl_FrontFacing) N = -N;        // double-sided materials: use the normal that faces the camera

	gPosition = vec4((viewMatrix * vec4(worldPosition, 1.0)).xyz, 1.0);
	gNormal   = vec4(normalize(mat3(viewMatrix) * N), 1.0);
}
