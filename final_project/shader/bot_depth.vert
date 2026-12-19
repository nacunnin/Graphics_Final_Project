#version 330 core

// Shadow pass: the same skinning as bot.vert, so the shadow matches the animated pose
layout(location = 0) in vec3 vertexPosition;
layout(location = 3) in vec4 vertexJoints;
layout(location = 4) in vec4 vertexWeights;

uniform mat4 MVP;             // lightVP * modelMatrix
uniform mat4 jointMatrices[48];
uniform bool skinned;
uniform mat4 nodeMatrix;

void main() {
	mat4 skinMatrix = nodeMatrix;
	if (skinned) {
		skinMatrix =
			vertexWeights.x * jointMatrices[int(vertexJoints.x)] +
			vertexWeights.y * jointMatrices[int(vertexJoints.y)] +
			vertexWeights.z * jointMatrices[int(vertexJoints.z)] +
			vertexWeights.w * jointMatrices[int(vertexJoints.w)];
	}
	gl_Position = MVP * (skinMatrix * vec4(vertexPosition, 1.0));
}