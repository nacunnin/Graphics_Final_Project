
#version 330 core

// Input attributes
layout(location = 0) in vec3 vertexPosition;
layout(location = 1) in vec2 vertexUV;
layout(location = 2) in vec3 vertexNormal;

// Transformation matrices
uniform mat4 MVP;
uniform mat4 modelMatrix;
uniform mat3 normalMatrix;
uniform mat4 lightSpaceMVP;
uniform mat4 nodeMatrix;

// Output data
out vec2 uv;
out vec3 worldPosition;
out vec3 worldNormal;
out vec4 shadowPosition;

void main()
{
    // Apply node transformation first
    vec4 localPosition =
        nodeMatrix * vec4(vertexPosition, 1.0);

    // Transform to world coordinates
    vec4 worldPos = modelMatrix * localPosition;

    worldPosition = worldPos.xyz;

    // Account for both model and node transformations
    mat3 nodeNormalMatrix =
        transpose(inverse(mat3(nodeMatrix)));

    worldNormal = normalize(
        normalMatrix * nodeNormalMatrix * vertexNormal
    );

    // Camera projection
    gl_Position = MVP * localPosition;

    // Position in light space for shadow mapping
    shadowPosition = lightSpaceMVP * localPosition;

    uv = vertexUV;
}
