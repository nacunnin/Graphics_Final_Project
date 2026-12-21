#version 330 core

// SSAO geometry pass for the ground (see gbuffer.frag). The ground is flat and faces +Y.
in vec3 worldPosition;

uniform mat4 viewMatrix;

layout(location = 0) out vec4 gPosition;
layout(location = 1) out vec4 gNormal;

void main()
{
	gPosition = vec4((viewMatrix * vec4(worldPosition, 1.0)).xyz, 1.0);
	gNormal   = vec4(normalize(mat3(viewMatrix) * vec3(0.0, 1.0, 0.0)), 1.0);
}
