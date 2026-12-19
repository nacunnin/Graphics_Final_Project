#version 330 core

layout(location = 0) in vec3 vertexPosition;   // unit disc: centre at the origin, rim at radius 1
layout(location = 1) in float vertexEdge;      // 0 at the centre, 1 on the rim

uniform mat4 VP;
uniform vec3 centre;       // world position of the pond centre (y = water surface height)
uniform float radius;      // world units
uniform float phase;       // rotates the shoreline wobble so every pond has its own shape

out vec3 worldPosition;
out float edge;

// Wobbly shoreline: radius multiplier as a function of angle (between about 0.8 and 1.2).
// The ray tracer and the prop placement need the same function on the CPU.
float outline(float theta, float phase) {
	return 1.0
		+ 0.10 * sin(3.0 * theta + phase)
		+ 0.07 * sin(5.0 * theta + 1.7 * phase + 1.0)
		+ 0.04 * sin(9.0 * theta + 2.3 * phase);
}

void main() {
	vec2 p = vertexPosition.xz;
	if (vertexEdge > 0.5) {
		p *= outline(atan(p.y, p.x), phase);
	}

	worldPosition = vec3(centre.x + p.x * radius, centre.y, centre.z + p.y * radius);
	edge = vertexEdge;
	gl_Position = VP * vec4(worldPosition, 1.0);
}