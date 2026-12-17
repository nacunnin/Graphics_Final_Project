#version 330 core

// Attribute locations match MyBot::bindMesh (same as lab 4)
layout(location = 0) in vec3 vertexPosition;
layout(location = 1) in vec3 vertexNormal;
layout(location = 2) in vec2 vertexUV;
layout(location = 3) in vec4 vertexJoints;    // JOINTS_0
layout(location = 4) in vec4 vertexWeights;   // WEIGHTS_0

uniform mat4 MVP;             // vp * modelMatrix
uniform mat4 modelMatrix;
uniform mat3 normalMatrix;
uniform mat4 lightSpaceMVP;   // lightVP * modelMatrix

// Linear blend skinning (lab 4). Keep the array size equal to kMaxJoints in final_project.cpp
uniform mat4 jointMatrices[48];

// Meshes that are not skinned (the horns) use their node transform instead
uniform bool skinned;
uniform mat4 nodeMatrix;

out vec3 worldPosition;
out vec3 worldNormal;
out vec4 lightSpacePos;
out vec2 uv;

void main() {
	mat4 skinMatrix = nodeMatrix;
	if (skinned) {
		skinMatrix =
			vertexWeights.x * jointMatrices[int(vertexJoints.x)] +
			vertexWeights.y * jointMatrices[int(vertexJoints.y)] +
			vertexWeights.z * jointMatrices[int(vertexJoints.z)] +
			vertexWeights.w * jointMatrices[int(vertexJoints.w)];
	}

	vec4 skinnedPosition = skinMatrix * vec4(vertexPosition, 1.0);
	vec3 skinnedNormal   = mat3(skinMatrix) * vertexNormal;

	gl_Position   = MVP * skinnedPosition;
	worldPosition = (modelMatrix * skinnedPosition).xyz;
	worldNormal   = normalMatrix * skinnedNormal;
	lightSpacePos = lightSpaceMVP * skinnedPosition;
	uv            = vertexUV;
}