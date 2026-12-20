#version 330 core

// Fullscreen quad, used by the blur and the final composite. The positions are already in clip space.
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aTexCoords;

out vec2 uv;

void main()
{
	uv = aTexCoords;
	gl_Position = vec4(aPos, 1.0);
}
