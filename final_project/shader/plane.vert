#version 330 core

layout(location = 0) in vec3 vertexPosition;
layout(location = 1) in vec3 vertexColor;

uniform mat4 MVP;
uniform mat4 modelMatrix;
uniform mat4 lightSpaceMVP;   // lightVP * modelMatrix

out vec3 color;
out vec3 worldPosition;
out vec4 lightSpacePos;

void main() {
	gl_Position   = MVP * vec4(vertexPosition, 1.0);
	worldPosition = (modelMatrix * vec4(vertexPosition, 1.0)).xyz;
	lightSpacePos = lightSpaceMVP * vec4(vertexPosition, 1.0);
	color         = vertexColor;
}