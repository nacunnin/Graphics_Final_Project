#version 330 core

// The pond in the G-buffer pass. position.w = 2 marks "water" so the ray tracer knows where to trace a mirror ray.

in vec3 worldPosition;
in float edge;

uniform mat4 viewMatrix;

layout(location = 0) out vec4 gPosition;
layout(location = 1) out vec4 gNormal;

void main() {
	gPosition = vec4((viewMatrix * vec4(worldPosition, 1.0)).xyz, 2.0);
	// w = how far out from the centre this point is (0 centre, 1 rim). The ray tracer uses it to find the part of the
	// pond where the water fades out, because the ground shows through there.
	gNormal   = vec4(normalize(mat3(viewMatrix) * vec3(0.0, 1.0, 0.0)), edge);
}