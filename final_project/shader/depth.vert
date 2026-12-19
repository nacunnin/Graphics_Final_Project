
#version 330 core

layout(location = 0) in vec3 vertexPosition;

uniform mat4 MVP;
uniform mat4 nodeMatrix;

void main()
{
    gl_Position = MVP * nodeMatrix * vec4(vertexPosition, 1.0);
}
