#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/gtx/string_cast.hpp>

#include <glm/gtc/quaternion.hpp>

#include <render/shader.h>

#define TINYGLTF_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <tiny_gltf.h>

#include <vector>
#include <iostream>
#include <iomanip>
#define _USE_MATH_DEFINES
#include <math.h>
#include <set>
#include <algorithm>
#include <sstream>
#include <cstring>

#include <random>
#include <cstdint>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <memory>
#include <chrono>
#include <functional>
#include "raytracer.h"

#define BUFFER_OFFSET(i) ((char *)NULL + (i))

static GLFWwindow *window;
static int windowWidth = 1024;
static int windowHeight = 768;

static void key_callback(GLFWwindow *window, int key, int scancode, int action, int mode);
static void cursor_callback(GLFWwindow* window, double xpos, double ypos);
static glm::vec3 getCameraDirection();

static glm::vec3 eye_center;
static glm::vec3 lookat;
static glm::vec3 up(0, 1, 0);

// view control
static float viewAzimuth = -glm::half_pi<float>();
static float viewPolar = 0.0f;
static float viewDistance = 600.0f;

static bool firstMouse;
static float lastX;
static float lastY;

// Lighting: the moon is the light. It is a directional light, so its rays are parallel and do not fall off
// with distance. The direction is read off the sky texture: the -Z face of the sky cube, centred,
// 3/4 of the way up the face, which is the cube point (0, 0.5, -1). If the moon in your PNG is somewhere
// else, compute the direction from its pixel position (see the notes in the report).
static const glm::vec3 moonDirection = glm::normalize(glm::vec3(0.0f, 0.5f, -1.0f));	// from the scene towards the moon
static glm::vec3 lightIntensity = glm::vec3(0.55f, 0.65f, 1.0f);	// cool moonlight colour, E / Q change the brightness

// Shadow mapping: an orthographic shadow map looking along the moonlight, centred on the camera
static int shadowMapWidth = 4096;
static int shadowMapHeight = 4096;
static const float shadowExtent = 1400.0f;		// half-width of the shadow box in world units. Keep it >= fogEnd, so the edge of the shadows is always hidden by the fog
static const float lightDistance = 2000.0f;		// how far the shadow camera sits from the camera's ground point
static const float depthNear = 1.0f;			// DEPTH_NEAR / DEPTH_FAR in the shaders must match these two
static const float depthFar = 3600.0f;

// Fog. fogEnd must stay <= (R - 1) * cellSize so nothing pops in (R = cells loaded around the camera).
// fogColor should match the sky texture's horizon colour (use an eyedropper on the PNG).
// static glm::vec3 fogColor(0.23f, 0.23f, 0.39f);
static glm::vec3 fogColor(0.23f, 0.21f, 0.33f);
static float fogEnd = 1400.0f;
static float fogStartRatio = 0.4f;		// the fade starts at fogEnd * fogStartRatio
static float mistAmount = 0.3f;			// 0 turns the low mist off
static float mistFalloff = 0.004f;		// larger = thinner mist layer
static bool fogEnabled = true;

// Upload the fog settings to the program that is currently in use. Main pass only, not the shadow pass.
static void setFog(GLuint program) {
	float end = fogEnabled ? fogEnd : 1.0e9f;			// a huge end distance means no fog
	glUniform3fv(glGetUniformLocation(program, "cameraPos"), 1, &eye_center[0]);
	glUniform3fv(glGetUniformLocation(program, "fogColor"), 1, &fogColor[0]);
	glUniform1f(glGetUniformLocation(program, "fogStart"), fogEnabled ? fogEnd * fogStartRatio : 0.0f);
	glUniform1f(glGetUniformLocation(program, "fogEnd"), end);
	glUniform1f(glGetUniformLocation(program, "mistAmount"), fogEnabled ? mistAmount : 0.0f);
	glUniform1f(glGetUniformLocation(program, "mistFalloff"), mistFalloff);
}

// Lantern lights. Every lantern is a warm point light, but the shaders only light with the nearest few
// (maxLanternLights), which is more than ever stand close together. They are updated every frame
// (gatherLanternLights) and sent to the lit programs next to the fog (setLanterns). No shadows from them.
static const int maxLanternLights = 8;			// MAX_LANTERNS in the shaders must match this
static const glm::vec3 lanternColour(1.0f, 0.55f, 0.25f);		// warm candle colour
static float lanternIntensity = 6.0f;			// HDR brightness of the light
static const float lanternSoftness = 120.0f;	// distance where the light has fallen to half (about the size of a lantern)
static const float lanternRange = 700.0f;		// the light is zero beyond this distance
static const float lanternGlow = 6.0f;			// brightness of the lantern's own emissive texture
static std::vector<glm::vec3> lanternLights;	// world positions of the lights

static void setLanterns(GLuint program) {
	glUniform1i(glGetUniformLocation(program, "lanternCount"), (int)lanternLights.size());
	if (!lanternLights.empty())
		glUniform3fv(glGetUniformLocation(program, "lanternPos"), (GLsizei)lanternLights.size(), &lanternLights[0][0]);
	glm::vec3 colour = lanternColour * lanternIntensity;
	glUniform3fv(glGetUniformLocation(program, "lanternColour"), 1, &colour[0]);
	glUniform1f(glGetUniformLocation(program, "lanternSoftness"), lanternSoftness);
	glUniform1f(glGetUniformLocation(program, "lanternRange"), lanternRange);
}

// Bloom settings (see struct Bloom)
static bool bloomEnabled = true;
static float bloomStrength = 1.0f;				// how much of the blurred glow is added to the scene
static float exposure = 1.0f;					// brightness of the final image
static const int blurPasses = 10;				// 5 horizontal + 5 vertical Gaussian passes
static const int blurDownscale = 2;				// the blur runs at 1/2 the resolution: cheaper, and a wider glow

// Ambient occlusion (SSAO, see struct SSAO). The lit shaders multiply their ambient light by it.
static bool ssaoEnabled = true;
static const int ssaoKernelSize = 64;			// KERNEL_SIZE in ssao.frag must match
static const float ssaoRadius = 40.0f;			// world units: occluders up to this far from a surface count (a rock is about 30 high)
static const float ssaoBias = 1.5f;				// world units: avoids a surface occluding itself
static glm::mat4 currentView(1.0f);				// the camera's view matrix this frame (the G-buffer is in view space)
static glm::vec2 screenSize(1024.0f, 768.0f);	// framebuffer size this frame, in pixels

// The blurred SSAO texture is bound to texture unit 5 for the whole frame
static void setAO(GLuint program) {
	glUniform1i(glGetUniformLocation(program, "ssaoMap"), 5);
	glUniform2fv(glGetUniformLocation(program, "screenSize"), 1, &screenSize[0]);
	glUniform1f(glGetUniformLocation(program, "aoStrength"), ssaoEnabled ? 1.0f : 0.0f);
}

// ---------------------------------------------------------------------------
// Ray traced layer (the ray tracer itself is further down, see "CPU ray tracer").
// It runs on the CPU in the background and produces two small images of the screen:
//   rtReflection: the mirror reflection seen in the ponds (rgb = HDR colour x coverage, a = coverage)
//   rtShadow:     how much of the moon is visible from the ground (r = visibility, g = coverage, b = distance from the camera)
// pond.frag and plane.frag read them (texture units 6 and 7). The images are a few frames old, so the shaders look
// them up with the view-projection matrix that was used to trace them (rtViewProj), not the current one: that keeps
// a water point or a ground point glued to its own reflection / shadow while the camera moves.
// ---------------------------------------------------------------------------
static bool rayTraceEnabled = true;				// T toggles
static const float kRTViewMargin = 1.3f;				// the ray traced image sees 1.3x as far out (in tan of the half angle) as the window, in x and y, so a turning camera still finds its shadows and reflections in it. 1 = no margin. Cost: 1.3 x 1.3 = 1.7x the pixels
static int rayTraceDownscale = 4;				// the ray traced images are 1/4 of the window size in each direction. U cycles 2, 4, 8
static bool rtLayerValid = false;				// a finished ray traced image exists
static glm::mat4 rtLayerViewProj(1.0f);			// the camera that the image was traced with
static glm::vec3 rtLayerEye(0.0f);				// ... and where its eye was
static GLuint rtReflectionTex = 0, rtShadowTex = 0;
static bool rtShadowOnly = true;				// K: with ray tracing on (T), the ground shadows come from the ray tracer alone, so the soft shadows can be seen. Off: darker of the ray tracer and the shadow map
static bool rtDebugView = false;				// V: show the raw ray traced reflection in the ponds (magenta = no image there)
static int rtWaterPixels = 0, rtGroundPixels = 0;	// what the last finished image covered, for the title bar

static void setRayTraceLayer(GLuint program) {
	bool on = rayTraceEnabled && rtLayerValid;
	glUniform1f(glGetUniformLocation(program, "rtStrength"), on ? 1.0f : 0.0f);
	glUniformMatrix4fv(glGetUniformLocation(program, "rtViewProj"), 1, GL_FALSE, &rtLayerViewProj[0][0]);
	glUniform3fv(glGetUniformLocation(program, "rtEye"), 1, &rtLayerEye[0]);
	glUniform1f(glGetUniformLocation(program, "rtShadowOnly"), rtShadowOnly ? 1.0f : 0.0f);
	glUniform1f(glGetUniformLocation(program, "rtDebug"), rtDebugView ? 1.0f : 0.0f);
	glUniform1i(glGetUniformLocation(program, "rtReflection"), 6);
	glUniform1i(glGetUniformLocation(program, "rtShadow"), 7);
}

// Uniform locations of the geometry-pass programs (the lit vertex shader + gbuffer.frag)
struct GeoIDs {
	GLint mvp = -1, model = -1, normal = -1, node = -1, view = -1, texture = -1;
	GLint baseColor = -1, alpha = -1, joints = -1, skinned = -1;
};
static GeoIDs lookupGeoIDs(GLuint p) {
	GeoIDs g;
	g.mvp = glGetUniformLocation(p, "MVP");
	g.model = glGetUniformLocation(p, "modelMatrix");
	g.normal = glGetUniformLocation(p, "normalMatrix");
	g.node = glGetUniformLocation(p, "nodeMatrix");
	g.view = glGetUniformLocation(p, "viewMatrix");
	g.texture = glGetUniformLocation(p, "textureSampler");
	g.baseColor = glGetUniformLocation(p, "baseColorFactor");
	g.alpha = glGetUniformLocation(p, "alphaCutoff");
	g.joints = glGetUniformLocation(p, "jointMatrices");
	g.skinned = glGetUniformLocation(p, "skinned");
	return g;
}

// A quad that covers the whole screen (two triangles), used by the bloom and SSAO passes.
// The positions are already in clip space, so the vertex shader (bloom_quad.vert) only passes them on.
static void drawFullscreenQuad() {
	static GLuint vao = 0, vbo = 0;
	if (!vao) {
		float quad[] = {		// x, y, z, u, v
			-1.0f,  1.0f, 0.0f,  0.0f, 1.0f,
			-1.0f, -1.0f, 0.0f,  0.0f, 0.0f,
			 1.0f,  1.0f, 0.0f,  1.0f, 1.0f,
			 1.0f, -1.0f, 0.0f,  1.0f, 0.0f,
		};
		glGenVertexArrays(1, &vao);
		glGenBuffers(1, &vbo);
		glBindVertexArray(vao);
		glBindBuffer(GL_ARRAY_BUFFER, vbo);
		glBufferData(GL_ARRAY_BUFFER, sizeof(quad), quad, GL_STATIC_DRAW);
		glEnableVertexAttribArray(0);
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void*)0);
		glEnableVertexAttribArray(1);
		glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void*)(3 * sizeof(float)));
	}
	glBindVertexArray(vao);
	glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
	glBindVertexArray(0);
}

// The sky texture and fogColor are display colours. The scene is rendered in HDR and tone mapped once at the
// end (bloom_final.frag), so they are converted to the HDR value that the tone map turns back into the same
// colour (the shaders do the same, see toHDR). Used for the clear colour.
static glm::vec3 displayToHDR(const glm::vec3 &c) {
	glm::vec3 l = glm::min(glm::pow(c, glm::vec3(2.2f)), glm::vec3(0.95f));
	return l / (glm::vec3(1.0f) - l);
}

// Animation (as in lab 4)
static bool playAnimation = true;
static float playbackSpeed = 1.0f;

// The skinning shader has a fixed-size joint matrix array
static const size_t kMaxJoints = 48;

static GLuint LoadTextureTileBox(const char* texture_file_path) {
	int w, h, channels;
	unsigned char* img = stbi_load(texture_file_path, &w, &h, &channels, 3);

	if (!img) {
		std::cerr << "Failed to load: " << texture_file_path << '\n';
		return 0;
	}

	std::cout << "1. Image loaded\n";

	GLuint texture;
	glGenTextures(1, &texture);
	std::cout << "2. Texture generated: " << texture << '\n';

	glBindTexture(GL_TEXTURE_2D, texture);
	std::cout << "3. Texture bound\n";

	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
	std::cout << "4. Parameters set\n";

	std::cout << "Width: " << w
		  << ", Height: " << h
		  << ", Channels: " << channels << '\n';

	std::cout << "Expected RGB bytes: "
			  << static_cast<size_t>(w) * h * 3 << '\n';

	std::cout << "Image pointer: "
			  << static_cast<void*>(img) << '\n';


	// rows tightly packed with no padding - correct texture rendering
	glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

	glTexImage2D(
		GL_TEXTURE_2D, 0, GL_RGB,
		w, h, 0, GL_RGB, GL_UNSIGNED_BYTE, img
	);
	std::cout << "5. Image uploaded\n";

	glGenerateMipmap(GL_TEXTURE_2D);
	std::cout << "6. Mipmaps generated\n";

	stbi_image_free(img);
	std::cout << "7. Image memory freed\n";

	return texture;
}

static GLuint LoadTextureSkyBox(const char* texture_file_path) {
	int w, h, channels;
	unsigned char* img = stbi_load(texture_file_path, &w, &h, &channels, 3);

	if (!img) {
		std::cerr << "Failed to load: " << texture_file_path << '\n';
		return 0;
	}

	std::cout << "1. Image loaded\n";

	GLuint texture;
	glGenTextures(1, &texture);
	std::cout << "2. Texture generated: " << texture << '\n';

	glBindTexture(GL_TEXTURE_2D, texture);
	std::cout << "3. Texture bound\n";

	// remove seams
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
	std::cout << "4. Parameters set\n";

	std::cout << "Width: " << w
		  << ", Height: " << h
		  << ", Channels: " << channels << '\n';

	std::cout << "Expected RGB bytes: "
			  << static_cast<size_t>(w) * h * 3 << '\n';

	std::cout << "Image pointer: "
			  << static_cast<void*>(img) << '\n';


	// rows tightly packed with no padding - correct texture rendering
	glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

	glTexImage2D(
		GL_TEXTURE_2D, 0, GL_RGB,
		w, h, 0, GL_RGB, GL_UNSIGNED_BYTE, img
	);
	std::cout << "5. Image uploaded\n";

	glGenerateMipmap(GL_TEXTURE_2D);
	std::cout << "6. Mipmaps generated\n";

	stbi_image_free(img);
	std::cout << "7. Image memory freed\n";

	return texture;
}
void setUV(GLfloat* uv, int face, float uMin, float vMin, float uMax, float vMax)
{
	const float eu = 1.0f / 1024.0f;  // one texel horizontally
	const float ev = 1.0f / 768.0f;   // one texel vertically
	uMin += eu; uMax -= eu;
	vMin += ev; vMax -= ev;

	int i = face * 8;
	uv[i + 0] = uMax; uv[i + 1] = vMax;
	uv[i + 2] = uMin; uv[i + 3] = vMax;
	uv[i + 4] = uMin; uv[i + 5] = vMin;
	uv[i + 6] = uMax; uv[i + 7] = vMin;
}

struct SkyBox {
	glm::vec3 position;		// Position of the box
	glm::vec3 scale;		// Size of the box in each axis
	const char *texture;


	// need to be seen from inside
	GLfloat vertex_buffer_data[72] = {	// Vertex definition for a canonical box
		// Front face (+Z on skybox)
		-1.0f, -1.0f, 1.0f,
		1.0f, -1.0f, 1.0f,
		1.0f, 1.0f, 1.0f,
		-1.0f, 1.0f, 1.0f,

		// Back face (-Z)
		1.0f, -1.0f, -1.0f,
		-1.0f, -1.0f, -1.0f,
		-1.0f, 1.0f, -1.0f,
		1.0f, 1.0f, -1.0f,

		// Left face (-X)
		-1.0f, -1.0f, -1.0f,
		-1.0f, -1.0f, 1.0f,
		-1.0f, 1.0f, 1.0f,
		-1.0f, 1.0f, -1.0f,

		// Right  (+X)
		1.0f, -1.0f, 1.0f,
		1.0f, -1.0f, -1.0f,
		1.0f, 1.0f, -1.0f,
		1.0f, 1.0f, 1.0f,

		// Top face (+Y)
		-1.0f, 1.0f, 1.0f,
		1.0f, 1.0f, 1.0f,
		1.0f, 1.0f, -1.0f,
		-1.0f, 1.0f, -1.0f,

		// Bottom face (-Y)
		-1.0f, -1.0f, -1.0f,
		1.0f, -1.0f, -1.0f,
		1.0f, -1.0f, 1.0f,
		-1.0f, -1.0f, 1.0f,
	};

	GLfloat color_buffer_data[72] = {
		// Front, red
		1.0f, 0.0f, 0.0f,
		1.0f, 0.0f, 0.0f,
		1.0f, 0.0f, 0.0f,
		1.0f, 0.0f, 0.0f,

		// Back, yellow
		1.0f, 1.0f, 0.0f,
		1.0f, 1.0f, 0.0f,
		1.0f, 1.0f, 0.0f,
		1.0f, 1.0f, 0.0f,

		// Left, green
		0.0f, 1.0f, 0.0f,
		0.0f, 1.0f, 0.0f,
		0.0f, 1.0f, 0.0f,
		0.0f, 1.0f, 0.0f,

		// Right, cyan
		0.0f, 1.0f, 1.0f,
		0.0f, 1.0f, 1.0f,
		0.0f, 1.0f, 1.0f,
		0.0f, 1.0f, 1.0f,

		// Top, blue
		0.0f, 0.0f, 1.0f,
		0.0f, 0.0f, 1.0f,
		0.0f, 0.0f, 1.0f,
		0.0f, 0.0f, 1.0f,

		// Bottom, magenta
		1.0f, 0.0f, 1.0f,
		1.0f, 0.0f, 1.0f,
		1.0f, 0.0f, 1.0f,
		1.0f, 0.0f, 1.0f,
	};

	GLuint index_buffer_data[36] = {		// 12 triangle faces of a box
		0, 2, 1,
		0, 3, 2,

		4, 6, 5,
		4, 7, 6,

		8, 10, 9,
		8, 11, 10,

		12, 14, 13,
		12, 15, 14,

		16, 18, 17,
		16, 19, 18,

		20, 22, 21,
		20, 23, 22
	};

    // TODO: Define UV buffer data
    // ---------------------------
	GLfloat uv_buffer_data[48] = {
		// Front (+Z)
		0.0f, 1.0f,
		1.0f, 1.0f,
		1.0f, 0.0f,
		0.0f, 0.0f,
		// Back (-Z)
		0.0f, 1.0f,
		1.0f, 1.0f,
		1.0f, 0.0f,
		0.0f, 0.0f,
		// Left (-X)
		0.0f, 1.0f,
		1.0f, 1.0f,
		1.0f, 0.0f,
		0.0f, 0.0f,
		// Right (+X)
		0.0f, 1.0f,
		1.0f, 1.0f,
		1.0f, 0.0f,
		0.0f, 0.0f,
		// Top (+Y)
		0.0f, 1.0f,
		1.0f, 1.0f,
		1.0f, 0.0f,
		0.0f, 0.0f,
		// Bottom (-Y)
		0.0f, 1.0f,
		1.0f, 1.0f,
		1.0f, 0.0f,
		0.0f, 0.0f,
	};

    // ---------------------------

	// OpenGL buffers
	GLuint vertexArrayID;
	GLuint vertexBufferID;
	GLuint indexBufferID;
	GLuint colorBufferID;
	GLuint uvBufferID;
	GLuint textureID;

	// Shader variable IDs
	GLuint mvpMatrixID;
	GLuint textureSamplerID;
	GLuint programID;


	void initialize(glm::vec3 position, glm::vec3 scale) {
		// Define scale of the building geometry
		this->position = position;
		this->scale = scale;

		// Create a vertex array object
		glGenVertexArrays(1, &vertexArrayID);
		glBindVertexArray(vertexArrayID);

		// Create a vertex buffer object to store the vertex data
		glGenBuffers(1, &vertexBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glBufferData(GL_ARRAY_BUFFER, sizeof(vertex_buffer_data), vertex_buffer_data, GL_STATIC_DRAW);

		// Create a vertex buffer object to store the color data
        // TODO:
		glGenBuffers(1, &colorBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, colorBufferID);
		glBufferData(GL_ARRAY_BUFFER, sizeof(color_buffer_data), color_buffer_data, GL_STATIC_DRAW);

		// TODO: Create a vertex buffer object to store the UV data
		// --------------------------------------------------------

		// face order:
		// 0 = +Z, 1 = -Z, 2 = -X,
		// 3 = +X, 4 = +Y, 5 = -Y

		// divide columns by 4
		// divide rows by 3
		float du = 1.0f/4.0f;
		float dv = 1.0f/3.0f;


		setUV(uv_buffer_data, 0, du,     dv, 2*du, 2*dv); // +Z
		setUV(uv_buffer_data, 1, 3*du,   dv, 4*du, 2*dv); // -Z
		setUV(uv_buffer_data, 2, 2*du,   dv, 3*du, 2*dv); // -X
		setUV(uv_buffer_data, 3, 0.0f,   dv, du,   2*dv); // +X
		setUV(uv_buffer_data, 4, du,     0.0f, 2*du, dv); // +Y
		setUV(uv_buffer_data, 5, du,   2*dv, 2*du, 1.0f); // -Y


		glGenBuffers(1, &uvBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, uvBufferID);
		glBufferData(GL_ARRAY_BUFFER,sizeof(uv_buffer_data),uv_buffer_data, GL_STATIC_DRAW);
        // --------------------------------------------------------

		// Create an index buffer object to store the index data that defines triangle faces
		glGenBuffers(1, &indexBufferID);
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBufferID);
		glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(index_buffer_data), index_buffer_data, GL_STATIC_DRAW);

		// Create and compile our GLSL program from the shaders
		programID = LoadShadersFromFile("../final_project/shader/box.vert", "../final_project/shader/box.frag");
		if (programID == 0)
		{
			std::cerr << "Failed to load shaders." << std::endl;
		}

		// Get a handle for our "MVP" uniform
		mvpMatrixID = glGetUniformLocation(programID, "MVP");

        // TODO: Load a texture
        // --------------------
		textureID = LoadTextureSkyBox("../final_project/sky.png");
		std::cout << "Texture loaded, ID = " << textureID << '\n';

		textureSamplerID = glGetUniformLocation(programID, "textureSampler");
		std::cout << "Initialize finished\n";

        // TODO: Get a handle to texture sampler
        // -------------------------------------
		textureSamplerID = glGetUniformLocation(programID,"textureSampler");

        // -------------------------------------
	}

	void render(glm::mat4 cameraMatrix) {
		glUseProgram(programID);
		glUniform3fv(glGetUniformLocation(programID, "fogColor"), 1, &fogColor[0]);
		glBindVertexArray(vertexArrayID);	// Model::drawMesh leaves VAO 0 bound, so always bind our own

		glEnableVertexAttribArray(0);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glEnableVertexAttribArray(1);
		glBindBuffer(GL_ARRAY_BUFFER, colorBufferID);
		glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBufferID);

		// TODO: Model transform
		// -----------------------
        glm::mat4 modelMatrix = glm::mat4(1.0f);

		modelMatrix = glm::translate(modelMatrix, position);  // translate first
        // Scale the box along each axis to make it look like a building
		modelMatrix = glm::scale(modelMatrix, scale);
        // ----------------------

		// Set model-view-projection matrix
		glm::mat4 mvp = cameraMatrix * modelMatrix;
		glUniformMatrix4fv(mvpMatrixID, 1, GL_FALSE, &mvp[0][0]);

		// TODO: Enable UV buffer and texture sampler
		// ------------------------------------------
		glEnableVertexAttribArray(2);
		glBindBuffer(GL_ARRAY_BUFFER, uvBufferID);
		glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, 0, 0);
		// Set textureSampler to use texture unit 0
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, textureID);
		glUniform1i(textureSamplerID, 0);
        // ------------------------------------------

		// Draw the box
		glDrawElements(
			GL_TRIANGLES,      // mode
			36,    			   // number of indices
			GL_UNSIGNED_INT,   // type
			(void*)0           // element array buffer offset
		);

		glDisableVertexAttribArray(0);
		glDisableVertexAttribArray(1);
        //glDisableVertexAttribArray(2);
	}

	void cleanup() {
		glDeleteBuffers(1, &vertexBufferID);
		glDeleteBuffers(1, &colorBufferID);
		glDeleteBuffers(1, &indexBufferID);
		glDeleteVertexArrays(1, &vertexArrayID);
		//glDeleteBuffers(1, &uvBufferID);
		//glDeleteTextures(1, &textureID);
		glDeleteProgram(programID);
	}
};

// Depth-only framebuffer that the scene is rendered into from the light's point of view.
// from lab 3 (made into its own object)
struct ShadowMap {
	GLuint frameBufferID = 0;
	GLuint depthTextureID = 0;

	void initialize() {
		glGenFramebuffers(1, &frameBufferID);
		glBindFramebuffer(GL_FRAMEBUFFER, frameBufferID);

		glGenTextures(1, &depthTextureID);
		glBindTexture(GL_TEXTURE_2D, depthTextureID);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, shadowMapWidth, shadowMapHeight, 0,
					 GL_DEPTH_COMPONENT, GL_FLOAT, NULL);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
		// outside the light's frustum counts as "nothing in the way" (max depth)
		float borderColor[] = { 1.0f, 1.0f, 1.0f, 1.0f };
		glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, borderColor);

		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, depthTextureID, 0);
		glDrawBuffer(GL_NONE);	// no colour output
		glReadBuffer(GL_NONE);

		if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
			std::cerr << "Shadow map framebuffer is incomplete." << std::endl;
		}
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
	}

	// Start the light's view pass
	void begin() {
		glBindFramebuffer(GL_FRAMEBUFFER, frameBufferID);
		glViewport(0, 0, shadowMapWidth, shadowMapHeight);
		glClear(GL_DEPTH_BUFFER_BIT);
	}

	// Back to the window. Uses the framebuffer size, which differs from the window size on HiDPI screens.
	void end(int fbWidth, int fbHeight) {
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glViewport(0, 0, fbWidth, fbHeight);
	}

	void cleanup() {
		glDeleteFramebuffers(1, &frameBufferID);
		glDeleteTextures(1, &depthTextureID);
	}
};

// ---------------------------------------------------------------------------
// Bloom (LearnOpenGL, Advanced Lighting / Bloom). The scene is drawn into a floating-point (HDR)
// framebuffer with TWO colour outputs: the scene itself, and only the parts brighter than a threshold.
// The bright image is blurred (Gaussian, ping-pong between two framebuffers) and added back onto the scene
// when it is tone mapped and drawn to the window.
// ---------------------------------------------------------------------------
struct Bloom {
	GLuint hdrFBO = 0;					// the scene is drawn into this
	GLuint sceneTex[2] = { 0, 0 };		// colour attachment 0 = scene, 1 = bright parts only
	GLuint depthRBO = 0;				// depth buffer (a renderbuffer, nothing needs to read it)
	GLuint pingFBO[2] = { 0, 0 };		// two framebuffers for the blur: read one, write the other
	GLuint pingTex[2] = { 0, 0 };
	GLuint blurProgram = 0, finalProgram = 0;
	int width = 0, height = 0;			// size of the HDR buffers (the window)
	int blurWidth = 0, blurHeight = 0;	// size of the blur buffers

	// A floating-point colour texture. 16 bits per channel so values above 1.0 survive.
	static GLuint makeTexture(int w, int h) {
		GLuint tex;
		glGenTextures(1, &tex);
		glBindTexture(GL_TEXTURE_2D, tex);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, w, h, 0, GL_RGBA, GL_FLOAT, NULL);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);	// so the blur does not wrap round the screen
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		return tex;
	}

	void initialize() {
		blurProgram = LoadShadersFromFile("../final_project/shader/bloom_quad.vert", "../final_project/shader/blur.frag");
		finalProgram = LoadShadersFromFile("../final_project/shader/bloom_quad.vert", "../final_project/shader/bloom_final.frag");
	}

	void destroyBuffers() {
		if (hdrFBO) glDeleteFramebuffers(1, &hdrFBO);
		if (depthRBO) glDeleteRenderbuffers(1, &depthRBO);
		glDeleteTextures(2, sceneTex);
		glDeleteFramebuffers(2, pingFBO);
		glDeleteTextures(2, pingTex);
		hdrFBO = depthRBO = 0;
		sceneTex[0] = sceneTex[1] = pingFBO[0] = pingFBO[1] = pingTex[0] = pingTex[1] = 0;
	}

	// (Re)create the framebuffers for a window of w x h
	void resize(int w, int h) {
		destroyBuffers();
		width = w;
		height = h;
		blurWidth = std::max(w / blurDownscale, 1);
		blurHeight = std::max(h / blurDownscale, 1);

		// HDR framebuffer: two colour attachments (multiple render targets) + depth
		glGenFramebuffers(1, &hdrFBO);
		glBindFramebuffer(GL_FRAMEBUFFER, hdrFBO);
		for (int i = 0; i < 2; ++i) {
			sceneTex[i] = makeTexture(w, h);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + i, GL_TEXTURE_2D, sceneTex[i], 0);
		}
		glGenRenderbuffers(1, &depthRBO);
		glBindRenderbuffer(GL_RENDERBUFFER, depthRBO);
		glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, w, h);
		glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depthRBO);
		// Tell OpenGL that the fragment shaders write to both attachments (location 0 and location 1)
		GLenum attachments[2] = { GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1 };
		glDrawBuffers(2, attachments);
		if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
			std::cerr << "HDR framebuffer is incomplete." << std::endl;

		// Ping-pong framebuffers for the blur
		glGenFramebuffers(2, pingFBO);
		for (int i = 0; i < 2; ++i) {
			glBindFramebuffer(GL_FRAMEBUFFER, pingFBO[i]);
			pingTex[i] = makeTexture(blurWidth, blurHeight);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, pingTex[i], 0);
			if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
				std::cerr << "Blur framebuffer is incomplete." << std::endl;
		}
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
	}

	// Start drawing the scene: bind the HDR framebuffer and clear it. fogHDR is the sky's colour at the horizon.
	void begin(int w, int h, const glm::vec3 &fogHDR) {
		if (w != width || h != height) resize(w, h);
		glBindFramebuffer(GL_FRAMEBUFFER, hdrFBO);
		glViewport(0, 0, w, h);
		// Not glClear: the two attachments need different clear colours. The scene starts as fog, the bright image as black.
		float scene[4] = { fogHDR.r, fogHDR.g, fogHDR.b, 1.0f };
		float black[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
		glClearBufferfv(GL_COLOR, 0, scene);
		glClearBufferfv(GL_COLOR, 1, black);
		glClear(GL_DEPTH_BUFFER_BIT);
	}

	void drawQuad() { drawFullscreenQuad(); }

	// Blur the bright image, then draw scene + glow to the window
	void end() {
		glDisable(GL_DEPTH_TEST);
		glDisable(GL_CULL_FACE);
		glDisable(GL_BLEND);

		bool horizontal = true;
		if (bloomEnabled) {
			glViewport(0, 0, blurWidth, blurHeight);
			glUseProgram(blurProgram);
			glUniform1i(glGetUniformLocation(blurProgram, "image"), 0);
			glUniform2f(glGetUniformLocation(blurProgram, "texelSize"), 1.0f / blurWidth, 1.0f / blurHeight);
			GLint horizontalID = glGetUniformLocation(blurProgram, "horizontal");
			glActiveTexture(GL_TEXTURE0);
			for (int i = 0; i < blurPasses; ++i) {
				glBindFramebuffer(GL_FRAMEBUFFER, pingFBO[horizontal]);
				glUniform1i(horizontalID, horizontal);
				// The first pass reads the bright image; every other pass reads what the previous pass wrote
				glBindTexture(GL_TEXTURE_2D, i == 0 ? sceneTex[1] : pingTex[!horizontal]);
				drawQuad();
				horizontal = !horizontal;
			}
		}

		// Final: scene + blurred bright parts, tone mapped, to the window. The last pass wrote to pingTex[!horizontal].
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glViewport(0, 0, width, height);
		glUseProgram(finalProgram);
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, sceneTex[0]);
		glActiveTexture(GL_TEXTURE1);
		glBindTexture(GL_TEXTURE_2D, bloomEnabled ? pingTex[!horizontal] : sceneTex[1]);
		glUniform1i(glGetUniformLocation(finalProgram, "scene"), 0);
		glUniform1i(glGetUniformLocation(finalProgram, "bloomBlur"), 1);
		glUniform1f(glGetUniformLocation(finalProgram, "exposure"), exposure);
		glUniform1f(glGetUniformLocation(finalProgram, "bloomStrength"), bloomEnabled ? bloomStrength : 0.0f);
		drawQuad();

		glActiveTexture(GL_TEXTURE0);
		glEnable(GL_DEPTH_TEST);
		glEnable(GL_CULL_FACE);
	}

	void cleanup() {
		destroyBuffers();
		glDeleteProgram(blurProgram);
		glDeleteProgram(finalProgram);
	}
};

// ---------------------------------------------------------------------------
// SSAO (LearnOpenGL, Advanced Lighting / SSAO). Every frame, before the lit pass:
//  1. geometry pass: the scene is drawn into a G-buffer holding the view-space position and normal of
//     what the camera sees at every pixel (gbuffer.frag)
//  2. SSAO pass: for each pixel, 64 sample points are placed in a hemisphere above the surface (ssao.frag).
//     The more of them end up behind visible geometry, the darker the pixel: 1 = open, 0 = enclosed
//  3. blur pass: removes the noise that the random rotation of the samples leaves (ssao_blur.frag)
// The lit shaders then multiply their ambient light by the result.
// ---------------------------------------------------------------------------
struct SSAO {
	GLuint gFBO = 0, gPosition = 0, gNormal = 0, gDepth = 0;		// the G-buffer
	GLuint ssaoFBO = 0, ssaoTex = 0;								// raw occlusion
	GLuint blurFBO = 0, blurTex = 0;								// blurred occlusion, the result
	GLuint noiseTex = 0;											// 4x4 random rotation vectors
	GLuint ssaoProgram = 0, blurProgram = 0;
	std::vector<glm::vec3> kernel;									// hemisphere samples in tangent space
	int width = 0, height = 0;

	static GLuint makeTexture(int w, int h, GLint internalFormat, GLenum format) {
		GLuint tex;
		glGenTextures(1, &tex);
		glBindTexture(GL_TEXTURE_2D, tex);
		glTexImage2D(GL_TEXTURE_2D, 0, internalFormat, w, h, 0, format, GL_FLOAT, NULL);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);	// positions must not be interpolated
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		return tex;
	}

	void initialize() {
		ssaoProgram = LoadShadersFromFile("../final_project/shader/bloom_quad.vert", "../final_project/shader/ssao.frag");
		blurProgram = LoadShadersFromFile("../final_project/shader/bloom_quad.vert", "../final_project/shader/ssao_blur.frag");

		std::mt19937 rng(1234u);
		std::uniform_real_distribution<float> random01(0.0f, 1.0f);

		// Kernel: random points in a hemisphere (z is "up", along the surface normal), most of them close to
		// the centre: the length grows with the square of the sample index
		for (int i = 0; i < ssaoKernelSize; ++i) {
			glm::vec3 sample(random01(rng) * 2.0f - 1.0f, random01(rng) * 2.0f - 1.0f, random01(rng));
			sample = glm::normalize(sample) * random01(rng);
			float scale = (float)i / ssaoKernelSize;
			scale = 0.1f + (1.0f - 0.1f) * scale * scale;			// lerp(0.1, 1.0, scale^2)
			kernel.push_back(sample * scale);
		}

		// Noise: 16 random vectors that turn the kernel around the normal (z = 0), tiled over the screen
		std::vector<glm::vec3> noise;
		for (int i = 0; i < 16; ++i)
			noise.push_back(glm::vec3(random01(rng) * 2.0f - 1.0f, random01(rng) * 2.0f - 1.0f, 0.0f));
		glGenTextures(1, &noiseTex);
		glBindTexture(GL_TEXTURE_2D, noiseTex);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, 4, 4, 0, GL_RGB, GL_FLOAT, &noise[0]);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
	}

	void destroyBuffers() {
		if (gFBO) glDeleteFramebuffers(1, &gFBO);
		if (ssaoFBO) glDeleteFramebuffers(1, &ssaoFBO);
		if (blurFBO) glDeleteFramebuffers(1, &blurFBO);
		if (gDepth) glDeleteRenderbuffers(1, &gDepth);
		GLuint tex[4] = { gPosition, gNormal, ssaoTex, blurTex };
		glDeleteTextures(4, tex);
		gFBO = ssaoFBO = blurFBO = gDepth = gPosition = gNormal = ssaoTex = blurTex = 0;
	}

	// (Re)create the buffers when the window size changes. Called every frame, it does nothing most of the time.
	void ensure(int w, int h) {
		if (w == width && h == height) return;
		destroyBuffers();
		width = w;
		height = h;

		// G-buffer: view-space position (32-bit float: positions go up to the far plane, and 16-bit floats are
		// only accurate to a whole unit out there) and normal, plus a depth buffer
		glGenFramebuffers(1, &gFBO);
		glBindFramebuffer(GL_FRAMEBUFFER, gFBO);
		gPosition = makeTexture(w, h, GL_RGBA32F, GL_RGBA);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, gPosition, 0);
		gNormal = makeTexture(w, h, GL_RGBA16F, GL_RGBA);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, gNormal, 0);
		GLenum attachments[2] = { GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1 };
		glDrawBuffers(2, attachments);
		glGenRenderbuffers(1, &gDepth);
		glBindRenderbuffer(GL_RENDERBUFFER, gDepth);
		glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, w, h);
		glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, gDepth);
		if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
			std::cerr << "SSAO G-buffer is incomplete." << std::endl;

		// One-channel occlusion buffers. Linear filtering, because the lit shaders sample the result.
		glGenFramebuffers(1, &ssaoFBO);
		glBindFramebuffer(GL_FRAMEBUFFER, ssaoFBO);
		ssaoTex = makeTexture(w, h, GL_R16F, GL_RED);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, ssaoTex, 0);
		if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
			std::cerr << "SSAO framebuffer is incomplete." << std::endl;

		glGenFramebuffers(1, &blurFBO);
		glBindFramebuffer(GL_FRAMEBUFFER, blurFBO);
		blurTex = makeTexture(w, h, GL_R16F, GL_RED);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, blurTex, 0);
		if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
			std::cerr << "SSAO blur framebuffer is incomplete." << std::endl;

		glBindFramebuffer(GL_FRAMEBUFFER, 0);
	}

	// Step 1: bind and clear the G-buffer. Draw the geometry after this (it is not drawn into the window).
	void beginGeometry() {
		glBindFramebuffer(GL_FRAMEBUFFER, gFBO);
		glViewport(0, 0, width, height);
		// Where nothing is drawn (the sky) the position is very far away and the normal is zero
		float farAway[4] = { 0.0f, 0.0f, -100000.0f, 0.0f };
		float none[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
		glClearBufferfv(GL_COLOR, 0, farAway);
		glClearBufferfv(GL_COLOR, 1, none);
		glClear(GL_DEPTH_BUFFER_BIT);
	}

	// Steps 2 and 3: work out the occlusion, then blur it
	void end(const glm::mat4 &projection) {
		glDisable(GL_DEPTH_TEST);
		glDisable(GL_CULL_FACE);
		glDisable(GL_BLEND);
		glViewport(0, 0, width, height);

		glBindFramebuffer(GL_FRAMEBUFFER, ssaoFBO);
		glUseProgram(ssaoProgram);
		glUniform3fv(glGetUniformLocation(ssaoProgram, "samples"), ssaoKernelSize, &kernel[0][0]);
		glUniformMatrix4fv(glGetUniformLocation(ssaoProgram, "projection"), 1, GL_FALSE, &projection[0][0]);
		glUniform2f(glGetUniformLocation(ssaoProgram, "noiseScale"), width / 4.0f, height / 4.0f);
		glUniform1f(glGetUniformLocation(ssaoProgram, "radius"), ssaoRadius);
		glUniform1f(glGetUniformLocation(ssaoProgram, "bias"), ssaoBias);
		glUniform1i(glGetUniformLocation(ssaoProgram, "gPosition"), 0);
		glUniform1i(glGetUniformLocation(ssaoProgram, "gNormal"), 1);
		glUniform1i(glGetUniformLocation(ssaoProgram, "texNoise"), 2);
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, gPosition);
		glActiveTexture(GL_TEXTURE1);
		glBindTexture(GL_TEXTURE_2D, gNormal);
		glActiveTexture(GL_TEXTURE2);
		glBindTexture(GL_TEXTURE_2D, noiseTex);
		drawFullscreenQuad();

		glBindFramebuffer(GL_FRAMEBUFFER, blurFBO);
		glUseProgram(blurProgram);
		glUniform1i(glGetUniformLocation(blurProgram, "ssaoInput"), 0);
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, ssaoTex);
		drawFullscreenQuad();

		glBindFramebuffer(GL_FRAMEBUFFER, 0);
		glEnable(GL_DEPTH_TEST);
		glEnable(GL_CULL_FACE);
	}

	// The result goes on texture unit 5 for the lit shaders (see setAO)
	void bindResult() {
		glActiveTexture(GL_TEXTURE5);
		glBindTexture(GL_TEXTURE_2D, blurTex);
		glActiveTexture(GL_TEXTURE0);
	}

	void cleanup() {
		destroyBuffers();
		glDeleteTextures(1, &noiseTex);
		glDeleteProgram(ssaoProgram);
		glDeleteProgram(blurProgram);
	}
};

// ---------------------------------------------------------------------------
// The ray tracer needs to know what the camera sees: the view-space position and normal of every pixel, with water
// flagged by w = 2 (the same G-buffer as the SSAO, see gbuffer.frag). It gets its own small G-buffer, the size of the
// ray traced image, and the scene is drawn into it again with a WIDER field of view than the window has. The extra
// margin lets the shaders look up a slightly old image after the camera has turned (see kRTViewMargin). The pass is
// only drawn when a new ray traced image is started (about 10 times a second), and then read back to the CPU.
// ---------------------------------------------------------------------------
struct GBufferReadback {
	GLuint fbo = 0, positionTex = 0, normalTex = 0, depthRB = 0;
	int width = 0, height = 0;

	void destroy() {
		if (fbo) glDeleteFramebuffers(1, &fbo);
		if (depthRB) glDeleteRenderbuffers(1, &depthRB);
		if (positionTex) {
			GLuint tex[2] = { positionTex, normalTex };
			glDeleteTextures(2, tex);
		}
		fbo = positionTex = normalTex = depthRB = 0;
	}

	void ensure(int w, int h) {
		if (w == width && h == height) return;
		destroy();
		width = w;
		height = h;
		glGenFramebuffers(1, &fbo);
		glBindFramebuffer(GL_FRAMEBUFFER, fbo);
		positionTex = SSAO::makeTexture(w, h, GL_RGBA32F, GL_RGBA);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, positionTex, 0);
		normalTex = SSAO::makeTexture(w, h, GL_RGBA16F, GL_RGBA);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, normalTex, 0);
		GLenum attachments[2] = { GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1 };
		glDrawBuffers(2, attachments);
		glGenRenderbuffers(1, &depthRB);
		glBindRenderbuffer(GL_RENDERBUFFER, depthRB);
		glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, w, h);
		glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depthRB);
		if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
			std::cerr << "G-buffer readback framebuffer is incomplete." << std::endl;
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
	}

	// Bind and clear it, like SSAO::beginGeometry. Draw the geometry after this.
	void beginGeometry() {
		glBindFramebuffer(GL_FRAMEBUFFER, fbo);
		glViewport(0, 0, width, height);
		float farAway[4] = { 0.0f, 0.0f, -100000.0f, 0.0f };		// the sky: w = 0
		float none[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
		glClearBufferfv(GL_COLOR, 0, farAway);
		glClearBufferfv(GL_COLOR, 1, none);
		glClear(GL_DEPTH_BUFFER_BIT);
	}

	// Copy both images to the CPU. Row 0 of the output is the bottom row of the image.
	void read(std::vector<glm::vec4> &position, std::vector<glm::vec4> &normal) {
		position.resize((size_t)width * height);
		normal.resize((size_t)width * height);
		glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
		glReadBuffer(GL_COLOR_ATTACHMENT0);
		glReadPixels(0, 0, width, height, GL_RGBA, GL_FLOAT, position.data());
		glReadBuffer(GL_COLOR_ATTACHMENT1);
		glReadPixels(0, 0, width, height, GL_RGBA, GL_FLOAT, normal.data());
		glBindFramebuffer(GL_FRAMEBUFFER, 0);
	}

	void cleanup() { destroy(); }
};

// Ground: a flat quad that is lit by the point light and receives shadows (ground.vert / ground.frag)
struct Plane {
	glm::vec3 position;		// Position of the plane
	glm::vec3 scale;		// Size of the plane in each axis

	GLfloat vertex_buffer_data[12] = {
		-1.0f, -1.0f, -1.0f,
		1.0f, -1.0f, -1.0f,
		1.0f, -1.0f, 1.0f,
		-1.0f, -1.0f, 1.0f,
	};

	// Placeholder albedo. It needs to be bright enough for shadows to show, so replace with a texture later.
	GLfloat color_buffer_data[12] = {
		0.30f, 0.35f, 0.22f,
		0.30f, 0.35f, 0.22f,
		0.30f, 0.35f, 0.22f,
		0.30f, 0.35f, 0.22f
	};

	GLuint index_buffer_data[6] = { // 2 triangle faces for plane
		0, 2, 1,
		0, 3, 2
	};

	// OpenGL buffers
	GLuint vertexArrayID;
	GLuint vertexBufferID;
	GLuint indexBufferID;
	GLuint colorBufferID;

	// Shader variable IDs
	GLuint programID;
	GLuint mvpMatrixID;
	GLuint modelMatrixID;
	GLuint lightSpaceMatrixID;
	GLuint shadowMapID;
	GLuint lightDirectionID;
	GLuint lightIntensityID;

	// SSAO geometry pass
	GLuint gProgramID = 0;
	GeoIDs g;

	// Ground texture
	GLuint textureID = 0;
	GLuint textureSamplerID;
	GLuint texScaleID;
	float texScale = 250.0f;	// world units covered by one repeat of the texture

	void initialize(glm::vec3 position, glm::vec3 scale, const char *texturePath, float texScale)
	{
		this->position = position;
		this->scale = scale;
		this->texScale = texScale;

		glGenVertexArrays(1, &vertexArrayID);
		glBindVertexArray(vertexArrayID);

		glGenBuffers(1, &vertexBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glBufferData(GL_ARRAY_BUFFER, sizeof(vertex_buffer_data), vertex_buffer_data, GL_STATIC_DRAW);

		glGenBuffers(1, &colorBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, colorBufferID);
		glBufferData(GL_ARRAY_BUFFER, sizeof(color_buffer_data), color_buffer_data, GL_STATIC_DRAW);

		glGenBuffers(1, &indexBufferID);
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBufferID);
		glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(index_buffer_data), index_buffer_data, GL_STATIC_DRAW);

		programID = LoadShadersFromFile("../final_project/shader/plane.vert", "../final_project/shader/plane.frag");
		if (programID == 0)
		{
			std::cerr << "Failed to load ground shaders." << std::endl;
		}

		gProgramID = LoadShadersFromFile("../final_project/shader/plane.vert", "../final_project/shader/gbuffer_plane.frag");
		g = lookupGeoIDs(gProgramID);

		mvpMatrixID        = glGetUniformLocation(programID, "MVP");
		modelMatrixID      = glGetUniformLocation(programID, "modelMatrix");
		lightSpaceMatrixID = glGetUniformLocation(programID, "lightSpaceMVP");
		shadowMapID        = glGetUniformLocation(programID, "shadowMap");
		lightDirectionID    = glGetUniformLocation(programID, "lightDirection");
		lightIntensityID   = glGetUniformLocation(programID, "lightIntensity");
		textureSamplerID   = glGetUniformLocation(programID, "groundTexture");
		texScaleID         = glGetUniformLocation(programID, "texScale");

		// The texture repeats (GL_REPEAT) and uses mipmaps, see LoadTextureTileBox
		textureID = LoadTextureTileBox(texturePath);

		// Optional: sharper ground at grazing angles (GL_EXT_texture_filter_anisotropic, widely supported)
		glBindTexture(GL_TEXTURE_2D, textureID);
		GLfloat maxAniso = 0.0f;
		glGetFloatv(0x84FF, &maxAniso);		// GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT
		if (maxAniso > 1.0f) glTexParameterf(GL_TEXTURE_2D, 0x84FE, std::min(maxAniso, 8.0f));

		glBindVertexArray(0);
	}

	void render(glm::mat4 vp, glm::mat4 lightVP, GLuint shadowTexture, glm::vec3 lightDir)
	{
		glUseProgram(programID);
		setFog(programID);
		setLanterns(programID);
			setAO(programID);
		setRayTraceLayer(programID);
		glBindVertexArray(vertexArrayID);

		glEnableVertexAttribArray(0);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glEnableVertexAttribArray(1);
		glBindBuffer(GL_ARRAY_BUFFER, colorBufferID);
		glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBufferID);

		glm::mat4 modelMatrix = glm::mat4(1.0f);
		modelMatrix = glm::translate(modelMatrix, position);
		modelMatrix = glm::scale(modelMatrix, scale);

		glm::mat4 mvp = vp * modelMatrix;
		glm::mat4 lightMVP = lightVP * modelMatrix;
		glUniformMatrix4fv(mvpMatrixID, 1, GL_FALSE, &mvp[0][0]);
		glUniformMatrix4fv(modelMatrixID, 1, GL_FALSE, &modelMatrix[0][0]);
		glUniformMatrix4fv(lightSpaceMatrixID, 1, GL_FALSE, &lightMVP[0][0]);
		glUniform3fv(lightDirectionID, 1, &lightDir[0]);
		glUniform3fv(lightIntensityID, 1, &lightIntensity[0]);

		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, shadowTexture);
		glUniform1i(shadowMapID, 0);

		// Ground texture on unit 1 (unit 0 holds the shadow map)
		glActiveTexture(GL_TEXTURE1);
		glBindTexture(GL_TEXTURE_2D, textureID);
		glUniform1i(textureSamplerID, 1);
		glUniform1f(texScaleID, texScale);
		glActiveTexture(GL_TEXTURE0);

		glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, (void*)0);

		glDisableVertexAttribArray(0);
		glDisableVertexAttribArray(1);
		glBindVertexArray(0);
	}

	// SSAO geometry pass: the ground's view-space position and normal into the G-buffer
	void renderGeometry(glm::mat4 vp)
	{
		glUseProgram(gProgramID);
		glBindVertexArray(vertexArrayID);

		glEnableVertexAttribArray(0);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glEnableVertexAttribArray(1);
		glBindBuffer(GL_ARRAY_BUFFER, colorBufferID);
		glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBufferID);

		glm::mat4 modelMatrix = glm::mat4(1.0f);
		modelMatrix = glm::translate(modelMatrix, position);
		modelMatrix = glm::scale(modelMatrix, scale);
		glm::mat4 mvp = vp * modelMatrix;
		glUniformMatrix4fv(g.mvp, 1, GL_FALSE, &mvp[0][0]);
		glUniformMatrix4fv(g.model, 1, GL_FALSE, &modelMatrix[0][0]);
		glUniformMatrix4fv(g.view, 1, GL_FALSE, &currentView[0][0]);

		glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, (void*)0);

		glDisableVertexAttribArray(0);
		glDisableVertexAttribArray(1);
		glBindVertexArray(0);
	}

	void cleanup() {
		glDeleteBuffers(1, &vertexBufferID);
		glDeleteBuffers(1, &colorBufferID);
		glDeleteBuffers(1, &indexBufferID);
		glDeleteVertexArrays(1, &vertexArrayID);
		glDeleteTextures(1, &textureID);
		glDeleteProgram(gProgramID);
		glDeleteProgram(programID);
	}
};

// ---------------------------------------------------------------------------
// Ponds: flat water discs a little above the ground (the ground quad sits at y = -1).
// One unit-disc mesh is shared; each pond is drawn with its own centre, radius and shoreline phase.
// pond.vert wobbles the rim (a factor between about 0.8 and 1.2), so props should keep out to 1.25 * radius.
// ---------------------------------------------------------------------------
static const float pondY = -0.4f;		// water surface height. Above the ground, below the props' bases

struct PondInstance {
	glm::vec3 centre;		// x and z matter, y is replaced by pondY
	float radius;			// world units, before the shoreline wobble
	float phase;			// changes the shoreline shape
};

struct Pond {
	static const int rimSegments = 128;

	GLuint vertexArrayID;
	GLuint vertexBufferID;
	GLuint edgeBufferID;
	GLuint indexBufferID;
	int indexCount = 0;

	GLuint programID;
	GLuint gProgramID = 0;		// the G-buffer version (pond.vert + gbuffer_pond.frag)
	GLuint vpID, centreID, radiusID, phaseID;
	GLuint lightDirectionID, lightIntensityID, timeID;

	void initialize() {
		// Triangle fan: vertex 0 is the centre, vertices 1..N are the rim
		std::vector<GLfloat> vertices;
		std::vector<GLfloat> edges;
		std::vector<GLuint> indices;

		vertices.insert(vertices.end(), { 0.0f, 0.0f, 0.0f });
		edges.push_back(0.0f);
		for (int i = 0; i < rimSegments; ++i) {
			float a = glm::two_pi<float>() * i / rimSegments;
			vertices.insert(vertices.end(), { cos(a), 0.0f, sin(a) });
			edges.push_back(1.0f);
		}
		for (int i = 0; i < rimSegments; ++i) {
			// Counter-clockwise seen from above (+Y)
			indices.push_back(0);
			indices.push_back(1 + (i + 1) % rimSegments);
			indices.push_back(1 + i);
		}
		indexCount = (int)indices.size();

		glGenVertexArrays(1, &vertexArrayID);
		glBindVertexArray(vertexArrayID);

		glGenBuffers(1, &vertexBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(GLfloat), vertices.data(), GL_STATIC_DRAW);
		glEnableVertexAttribArray(0);
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glGenBuffers(1, &edgeBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, edgeBufferID);
		glBufferData(GL_ARRAY_BUFFER, edges.size() * sizeof(GLfloat), edges.data(), GL_STATIC_DRAW);
		glEnableVertexAttribArray(1);
		glVertexAttribPointer(1, 1, GL_FLOAT, GL_FALSE, 0, 0);

		glGenBuffers(1, &indexBufferID);
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBufferID);
		glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.size() * sizeof(GLuint), indices.data(), GL_STATIC_DRAW);

		programID = LoadShadersFromFile("../final_project/shader/pond.vert", "../final_project/shader/pond.frag");
		if (programID == 0)
		{
			std::cerr << "Failed to load pond shaders." << std::endl;
		}

		gProgramID = LoadShadersFromFile("../final_project/shader/pond.vert", "../final_project/shader/gbuffer_pond.frag");

		vpID             = glGetUniformLocation(programID, "VP");
		centreID         = glGetUniformLocation(programID, "centre");
		radiusID         = glGetUniformLocation(programID, "radius");
		phaseID          = glGetUniformLocation(programID, "phase");
		lightDirectionID  = glGetUniformLocation(programID, "lightDirection");
		lightIntensityID = glGetUniformLocation(programID, "lightIntensity");
		timeID           = glGetUniformLocation(programID, "time");

		glBindVertexArray(0);
	}

	// Draw after the ground and before the opaque props. Ponds do not cast or receive shadows.
	void render(const glm::mat4 &vp, const std::vector<PondInstance> &ponds, const glm::vec3 &lightDir, float time) {
		if (ponds.empty()) return;

		glUseProgram(programID);
		setFog(programID);
		setRayTraceLayer(programID);
		glBindVertexArray(vertexArrayID);

		glUniformMatrix4fv(vpID, 1, GL_FALSE, &vp[0][0]);
		glUniform3fv(lightDirectionID, 1, &lightDir[0]);
		glUniform3fv(lightIntensityID, 1, &lightIntensity[0]);
		glUniform1f(timeID, time);

		// Soft, see-through shoreline: blend, and do not write depth so nothing behind the rim is hidden
		glEnable(GL_BLEND);
		glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
		glDepthMask(GL_FALSE);
		glDisable(GL_CULL_FACE);

		for (const PondInstance &p : ponds) {
			glm::vec3 centre(p.centre.x, pondY, p.centre.z);
			glUniform3fv(centreID, 1, &centre[0]);
			glUniform1f(radiusID, p.radius);
			glUniform1f(phaseID, p.phase);
			glDrawElements(GL_TRIANGLES, indexCount, GL_UNSIGNED_INT, (void*)0);
		}

		glEnable(GL_CULL_FACE);
		glDepthMask(GL_TRUE);
		glDisable(GL_BLEND);
		glBindVertexArray(0);
	}

	// G-buffer pass (see SSAO): the water goes into the G-buffer too, flagged as water (position w = 2), so the ray
	// tracer knows which pixels see water and where. The water is drawn solid here, no soft rim.
	void renderGeometry(const glm::mat4 &vp, const glm::mat4 &view, const std::vector<PondInstance> &ponds) {
		if (ponds.empty()) return;
		glUseProgram(gProgramID);
		glBindVertexArray(vertexArrayID);
		glUniformMatrix4fv(glGetUniformLocation(gProgramID, "VP"), 1, GL_FALSE, &vp[0][0]);
		glUniformMatrix4fv(glGetUniformLocation(gProgramID, "viewMatrix"), 1, GL_FALSE, &view[0][0]);
		glDisable(GL_CULL_FACE);
		for (const PondInstance &p : ponds) {
			glm::vec3 centre(p.centre.x, pondY, p.centre.z);
			glUniform3fv(glGetUniformLocation(gProgramID, "centre"), 1, &centre[0]);
			glUniform1f(glGetUniformLocation(gProgramID, "radius"), p.radius);
			glUniform1f(glGetUniformLocation(gProgramID, "phase"), p.phase);
			glDrawElements(GL_TRIANGLES, indexCount, GL_UNSIGNED_INT, (void*)0);
		}
		glEnable(GL_CULL_FACE);
		glBindVertexArray(0);
	}

	void cleanup() {
		glDeleteBuffers(1, &vertexBufferID);
		glDeleteBuffers(1, &edgeBufferID);
		glDeleteBuffers(1, &indexBufferID);
		glDeleteVertexArrays(1, &vertexArrayID);
		glDeleteProgram(programID);
		glDeleteProgram(gProgramID);
	}
};

// ---------------------------------------------------------------------------
// glTF material / texture helpers (shared by Model and MyBot)
// ---------------------------------------------------------------------------

// 1x1 white texture. Primitives without a base colour texture use it, so the
// sampler never reads an empty texture unit (which returns black).
static GLuint createWhiteTexture() {
	const unsigned char white[4] = {255, 255, 255, 255};
	GLuint t;
	glGenTextures(1, &t);
	glBindTexture(GL_TEXTURE_2D, t);
	glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, white);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	return t;
}

// Upload glTF texture #texIndex once and cache it. Returns 0 on failure.
// Colour textures are uploaded as sRGB so the GPU linearises them when sampling
// (the fragment shaders gamma-correct at the end).
static GLuint getGltfTexture(tinygltf::Model &model, int texIndex, std::map<int, GLuint> &cache) {
	auto it = cache.find(texIndex);
	if (it != cache.end()) return it->second;

	if (texIndex < 0 || texIndex >= (int)model.textures.size()) return 0;
	const tinygltf::Texture &tex = model.textures[texIndex];
	if (tex.source < 0 || tex.source >= (int)model.images.size()) {
		std::cerr << "Texture " << texIndex << " has no valid image source" << std::endl;
		return 0;
	}

	const tinygltf::Image &image = model.images[tex.source];
	if (image.image.empty()) {
		std::cerr << "Texture image has no pixel data: '" << image.uri << "'" << std::endl;
		return 0;
	}
	if (image.bits != 8 || (image.component != 3 && image.component != 4)) {
		std::cerr << "Unsupported texture format (bits=" << image.bits
				  << ", channels=" << image.component << "): '" << image.uri << "'" << std::endl;
		return 0;
	}

	GLenum format = (image.component == 4) ? GL_RGBA : GL_RGB;
	GLenum internalFormat = (image.component == 4) ? GL_SRGB8_ALPHA8 : GL_SRGB8;

	GLuint texid;
	glGenTextures(1, &texid);
	glBindTexture(GL_TEXTURE_2D, texid);
	glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
	glTexImage2D(GL_TEXTURE_2D, 0, internalFormat, image.width, image.height, 0,
				 format, GL_UNSIGNED_BYTE, image.image.data());
	glGenerateMipmap(GL_TEXTURE_2D);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

	std::cout << "Loaded texture '" << image.uri << "' " << image.width << "x" << image.height
			  << " (" << image.component << " channels)" << std::endl;

	cache[texIndex] = texid;
	return texid;
}

struct MaterialParams {
	GLuint texture;
	glm::vec4 baseColor;
	float alphaCutoff;		// fragments with alpha below this are discarded (0 = never)
	bool doubleSided;
	GLuint emissiveTexture;		// glTF emissive texture (a white texture if there is none)
	glm::vec3 emissiveFactor;	// glTF emissiveFactor, (0,0,0) = the material does not glow
};

// Look up the material of a primitive: base colour texture, colour factor, alpha mode
static MaterialParams getPrimitiveMaterial(tinygltf::Model &model, const tinygltf::Primitive &primitive,
										   std::map<int, GLuint> &cache, GLuint whiteTexture) {
	MaterialParams m;
	m.texture = whiteTexture;
	m.baseColor = glm::vec4(1.0f);
	m.alphaCutoff = 0.0f;
	m.doubleSided = false;
	m.emissiveTexture = whiteTexture;
	m.emissiveFactor = glm::vec3(0.0f);

	if (primitive.material < 0 || primitive.material >= (int)model.materials.size()) return m;
	const tinygltf::Material &mat = model.materials[primitive.material];

	const std::vector<double> &f = mat.pbrMetallicRoughness.baseColorFactor;
	if (f.size() == 4) m.baseColor = glm::vec4((float)f[0], (float)f[1], (float)f[2], (float)f[3]);

	if (mat.alphaMode == "MASK")       m.alphaCutoff = (float)mat.alphaCutoff;
	else if (mat.alphaMode == "BLEND") m.alphaCutoff = 0.5f;	// approximate blending with a cutout
	m.doubleSided = mat.doubleSided;

	// Emissive: light that the material gives off itself (the lantern's flame)
	if (mat.emissiveFactor.size() == 3)
		m.emissiveFactor = glm::vec3((float)mat.emissiveFactor[0], (float)mat.emissiveFactor[1], (float)mat.emissiveFactor[2]);
	if (mat.emissiveTexture.index >= 0) {
		GLuint e = getGltfTexture(model, mat.emissiveTexture.index, cache);	// sRGB, so already linear when sampled
		if (e) m.emissiveTexture = e;
	}

	const tinygltf::TextureInfo &bct = mat.pbrMetallicRoughness.baseColorTexture;
	if (bct.index >= 0) {
		if (bct.texCoord != 0)
			std::cerr << "Warning: material '" << mat.name << "' uses TEXCOORD_" << bct.texCoord
					  << " but only TEXCOORD_0 is bound" << std::endl;
		GLuint t = getGltfTexture(model, bct.index, cache);
		if (t) m.texture = t;
	}
	return m;
}

// An asset: one glTF loaded once (buffers, textures, programs). Where and how often it is drawn is
// decided by the caller, see beginPass() / drawInstance() below and PropInstance after this struct.
struct Model {
	float baseScale = 1.0f;		// brings the file's units to the size the asset should have in the world
	bool loaded = false;

	// Shader variable IDs
	GLuint mvpMatrixID;
	GLuint programID;

	// more variables for shadow and lighting etc.
	GLuint depthProgramID;
	GLuint modelMatrixID;
	GLuint normalMatrixID;
	GLuint objectColorID;

	GLuint lightSpaceMatrixID;
	GLuint depthMatrixID;

	GLuint shadowMapID;
	GLuint textureSamplerID;
	GLint baseColorFactorID = -1;
	GLint alphaCutoffID = -1;
	GLint emissiveSamplerID = -1;
	GLint emissiveFactorID = -1;
	GLint emissiveStrengthID = -1;
	GLuint gProgramID = 0;		// SSAO geometry pass: this asset's vertex shader + gbuffer.frag
	GeoIDs g;
	bool geomPass = false;		// true while drawing into the G-buffer
	float emissiveStrength = 0.0f;		// HDR brightness of this asset's emissive texture (0 = does not glow)
	glm::vec3 lightLocal = glm::vec3(0.0f);		// where this asset's light is, in the file's units (see setLightNode)
	bool mainPass = false;		// true while drawing with the lit program
	std::map<int, GLuint> textureCache;
	GLuint whiteTexture = 0;
	GLuint lightDirectionID;
	GLuint lightIntensityID;

	GLuint nodeMatrixID;
	GLuint depthNodeMatrixID;
	GLint activeNodeMatrixID = -1;

	std::vector<glm::mat4> nodeGlobalTransforms;
	std::map<int, size_t> meshFirstPrimitive;

	tinygltf::Model model;

	// size_t drawCount = 0;

	struct PrimitiveObject {
		GLuint vao;
		std::map<int, GLuint> vbos;
		GLuint texture = 0;
		glm::vec4 baseColor = glm::vec4(1.0f);
		float alphaCutoff = 0.0f;
		bool doubleSided = false;
		GLuint emissiveTexture = 0;
		glm::vec3 emissiveFactor = glm::vec3(0.0f);
	};
	std::vector<PrimitiveObject> primitiveObjects;

	bool loadModel(tinygltf::Model &model, const char *filename) {
		tinygltf::TinyGLTF loader;
		std::string err;
		std::string warn;

		bool res = loader.LoadASCIIFromFile(&model, &err, &warn, filename);
		if (!warn.empty()) {
			std::cout << "WARN: " << warn << std::endl;
		}

		if (!err.empty()) {
			std::cout << "ERR: " << err << std::endl;
		}

		if (!res)
			std::cout << "Failed to load glTF: " << filename << std::endl;
		else
			std::cout << "Loaded glTF: " << filename << std::endl;

		return res;
	}


glm::mat4 getNodeTransform(const tinygltf::Node& node)
{
    glm::mat4 transform(1.0f);

    // Use the supplied matrix if the node has one
    if (node.matrix.size() == 16) {
        transform = glm::make_mat4(node.matrix.data());
    }
    else {
        // Translation
        if (node.translation.size() == 3) {
            transform = glm::translate(
                transform,
                glm::vec3(
                    node.translation[0],
                    node.translation[1],
                    node.translation[2]
                )
            );
        }

        // Rotation: glTF stores quaternion as x, y, z, w
        if (node.rotation.size() == 4) {
            glm::quat q(
                node.rotation[3],
                node.rotation[0],
                node.rotation[1],
                node.rotation[2]
            );

            transform *= glm::mat4_cast(q);
        }

        // Scale
        if (node.scale.size() == 3) {
            transform = glm::scale(
                transform,
                glm::vec3(
                    node.scale[0],
                    node.scale[1],
                    node.scale[2]
                )
            );
        }
    }

    return transform;
}


// Calculate local transformation for every node
void computeLocalNodeTransform(
    const tinygltf::Model& model,
    int nodeIndex,
    std::vector<glm::mat4>& localTransforms)
{
    localTransforms[nodeIndex] =
        getNodeTransform(model.nodes[nodeIndex]);

    for (int child : model.nodes[nodeIndex].children) {
        computeLocalNodeTransform(
            model,
            child,
            localTransforms
        );
    }
}


// Calculate global transformation by combining parent and local transforms
void computeGlobalNodeTransform(
    const tinygltf::Model& model,
    const std::vector<glm::mat4>& localTransforms,
    int nodeIndex,
    const glm::mat4& parentTransform,
    std::vector<glm::mat4>& globalTransforms)
{
    globalTransforms[nodeIndex] =
        parentTransform * localTransforms[nodeIndex];

    for (int child : model.nodes[nodeIndex].children) {
        computeGlobalNodeTransform(
            model,
            localTransforms,
            child,
            globalTransforms[nodeIndex],
            globalTransforms
        );
    }
}


// Prepare transformations for all nodes in the default scene
void prepareNodeTransforms()
{
    std::vector<glm::mat4> localTransforms(
        model.nodes.size(),
        glm::mat4(1.0f)
    );

    nodeGlobalTransforms.resize(
        model.nodes.size(),
        glm::mat4(1.0f)
    );

    if (model.scenes.empty() ||
        model.defaultScene < 0 ||
        model.defaultScene >= static_cast<int>(model.scenes.size())) {
        std::cerr << "Invalid glTF scene." << std::endl;
        return;
    }

    const tinygltf::Scene& scene =
        model.scenes[model.defaultScene];

    // First calculate local transformations
    for (int root : scene.nodes) {
        computeLocalNodeTransform(
            model,
            root,
            localTransforms
        );
    }

    // Then calculate global transformations
    for (int root : scene.nodes) {
        computeGlobalNodeTransform(
            model,
            localTransforms,
            root,
            glm::mat4(1.0f),
            nodeGlobalTransforms
        );
    }
}


	// Size of the model: the glTF POSITION bounds of every mesh, with the node transforms applied
	glm::vec3 boundsMin = glm::vec3(0.0f);
	glm::vec3 boundsMax = glm::vec3(0.0f);

	void computeBounds()
	{
		glm::vec3 lo(1e30f), hi(-1e30f);
		for (size_t n = 0; n < model.nodes.size(); ++n) {
			const tinygltf::Node &node = model.nodes[n];
			if (node.mesh < 0) continue;
			for (const tinygltf::Primitive &prim : model.meshes[node.mesh].primitives) {
				auto it = prim.attributes.find("POSITION");
				if (it == prim.attributes.end()) continue;
				const tinygltf::Accessor &a = model.accessors[it->second];
				if (a.minValues.size() < 3 || a.maxValues.size() < 3) continue;
				for (int c = 0; c < 8; ++c) {		// the 8 corners of the box
					glm::vec3 corner((c & 1) ? a.maxValues[0] : a.minValues[0],
									 (c & 2) ? a.maxValues[1] : a.minValues[1],
									 (c & 4) ? a.maxValues[2] : a.minValues[2]);
					glm::vec3 w = glm::vec3(nodeGlobalTransforms[n] * glm::vec4(corner, 1.0f));
					lo = glm::min(lo, w);
					hi = glm::max(hi, w);
				}
			}
		}
		if (lo.x <= hi.x) {
			boundsMin = lo;
			boundsMax = hi;
		}
	}

	// The model's triangles for the ray tracer, in the file's units with the node transforms applied, in an RTMesh
	// with a BVH of its own (see raytracer.h). The instances in the world only add their placement and baseScale.
	// Pine needles and leaves are cut out of their triangles by the texture's alpha, so that is kept too.
	// Only for static (not skinned) models.
	std::shared_ptr<RTMesh> rtMesh;

	void buildRTMesh()
	{
		auto mesh = std::make_shared<RTMesh>();
		std::map<int, const RTTexture *> imageToTexture;			// one RTTexture per glTF image, shared by the primitives that use it

		for (size_t n = 0; n < model.nodes.size(); ++n) {
			const tinygltf::Node &node = model.nodes[n];
			if (node.mesh < 0) continue;
			for (const tinygltf::Primitive &prim : model.meshes[node.mesh].primitives) {
				if (prim.mode != TINYGLTF_MODE_TRIANGLES && prim.mode != -1) continue;
				auto it = prim.attributes.find("POSITION");
				if (it == prim.attributes.end()) continue;
				const tinygltf::Accessor &pa = model.accessors[it->second];
				if (pa.componentType != TINYGLTF_COMPONENT_TYPE_FLOAT || pa.type != TINYGLTF_TYPE_VEC3) continue;
				const tinygltf::BufferView &pv = model.bufferViews[pa.bufferView];
				const unsigned char *pdata = model.buffers[pv.buffer].data.data() + pv.byteOffset + pa.byteOffset;
				size_t pstride = pa.ByteStride(pv);

				// Texture coordinates, and the texture whose alpha cuts the shape out (alphaMode MASK)
				const unsigned char *tdata = nullptr;
				size_t tstride = 0;
				auto tit = prim.attributes.find("TEXCOORD_0");
				if (tit != prim.attributes.end()) {
					const tinygltf::Accessor &ta = model.accessors[tit->second];
					if (ta.componentType == TINYGLTF_COMPONENT_TYPE_FLOAT && ta.type == TINYGLTF_TYPE_VEC2) {
						const tinygltf::BufferView &tv = model.bufferViews[ta.bufferView];
						tdata = model.buffers[tv.buffer].data.data() + tv.byteOffset + ta.byteOffset;
						tstride = ta.ByteStride(tv);
					}
				}
				const RTTexture *alphaTexture = nullptr;
				float alphaCutoff = 0.5f;
				if (tdata && prim.material >= 0) {
					const tinygltf::Material &mat = model.materials[prim.material];
					int texIndex = mat.pbrMetallicRoughness.baseColorTexture.index;
					if (mat.alphaMode == "MASK" && texIndex >= 0 && model.textures[texIndex].source >= 0) {
						int image = model.textures[texIndex].source;
						auto found = imageToTexture.find(image);
						if (found == imageToTexture.end()) {
							const tinygltf::Image &img = model.images[image];
							auto tex = std::make_unique<RTTexture>();
							tex->width = img.width; tex->height = img.height; tex->channels = img.component;
							tex->pixels = img.image;
							found = imageToTexture.emplace(image, tex.get()).first;
							mesh->textures.push_back(std::move(tex));
						}
						alphaTexture = found->second;
						alphaCutoff = (float)mat.alphaCutoff;
					}
				}

				auto vertex = [&](size_t i) {
					const float *f = reinterpret_cast<const float *>(pdata + i * pstride);
					return glm::vec3(nodeGlobalTransforms[n] * glm::vec4(f[0], f[1], f[2], 1.0f));
				};
				auto texcoord = [&](size_t i) {
					if (!tdata) return glm::vec2(0.0f);
					const float *f = reinterpret_cast<const float *>(tdata + i * tstride);
					return glm::vec2(f[0], f[1]);
				};

				size_t count = pa.count;
				std::vector<size_t> index;
				if (prim.indices >= 0) {
					const tinygltf::Accessor &ia = model.accessors[prim.indices];
					const tinygltf::BufferView &iv = model.bufferViews[ia.bufferView];
					const unsigned char *idata = model.buffers[iv.buffer].data.data() + iv.byteOffset + ia.byteOffset;
					size_t istride = ia.ByteStride(iv);
					index.resize(ia.count);
					for (size_t i = 0; i < ia.count; ++i) {
						const unsigned char *q = idata + i * istride;
						if (ia.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE) index[i] = *q;
						else if (ia.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT) index[i] = *reinterpret_cast<const unsigned short *>(q);
						else index[i] = *reinterpret_cast<const unsigned int *>(q);
					}
				} else {
					index.resize(count);
					for (size_t i = 0; i < count; ++i) index[i] = i;
				}
				for (size_t i = 0; i + 2 < index.size(); i += 3) {
					size_t a = index[i], b = index[i + 1], c = index[i + 2];
					if (a >= count || b >= count || c >= count) continue;
					glm::vec3 va = vertex(a), vb = vertex(b), vc = vertex(c);
					if (glm::length(glm::cross(vb - va, vc - va)) < 1e-9f) continue;		// no area: nothing to hit
					RTPrim t = RTPrim::triangle(va, vb, vc, glm::vec3(0.5f));
					t.uv0 = texcoord(a); t.uv1 = texcoord(b); t.uv2 = texcoord(c);
					t.alphaTexture = alphaTexture;
					t.alphaCutoff = alphaCutoff;
					mesh->prims.push_back(t);
				}
			}
		}
		mesh->finish();
		rtMesh = mesh;
	}

	// Put the asset's light at the centre of the node with this name (the lantern's glass), in the file's
	// units with the node transforms applied. Without a match it goes 70% of the way up the model.
	void setLightNode(const char *nodeName)
	{
		lightLocal = glm::vec3(0.5f * (boundsMin.x + boundsMax.x), boundsMin.y + 0.7f * (boundsMax.y - boundsMin.y), 0.5f * (boundsMin.z + boundsMax.z));
		for (size_t n = 0; n < model.nodes.size(); ++n) {
			const tinygltf::Node &node = model.nodes[n];
			if (node.name != nodeName || node.mesh < 0) continue;
			const tinygltf::Primitive &prim = model.meshes[node.mesh].primitives[0];
			auto it = prim.attributes.find("POSITION");
			if (it == prim.attributes.end()) continue;
			const tinygltf::Accessor &a = model.accessors[it->second];
			if (a.minValues.size() < 3 || a.maxValues.size() < 3) continue;
			glm::vec3 centre(0.5f * (a.minValues[0] + a.maxValues[0]), 0.5f * (a.minValues[1] + a.maxValues[1]), 0.5f * (a.minValues[2] + a.maxValues[2]));
			lightLocal = glm::vec3(nodeGlobalTransforms[n] * glm::vec4(centre, 1.0f));
			return;
		}
		std::cerr << "Warning: node '" << nodeName << "' not found, the light goes 70% of the way up" << std::endl;
	}

	// Width, height and depth in world units (baseScale applied, instance scale not)
	glm::vec3 worldSize() const { return (boundsMax - boundsMin) * baseScale; }

	void initialize(const char* filename, float baseScale = 1.0f)
	{
		if (!loadModel(model, filename)) {
			return;
		}

		this->baseScale = baseScale;

		// Calculate glTF node transformations
		prepareNodeTransforms();
		computeBounds();

		// Fallback texture for primitives that have none
		whiteTexture = createWhiteTexture();

		// Prepare buffers for rendering
		primitiveObjects = bindModel(model);

		// Create shaders
		programID = LoadShadersFromFile(
			"../final_project/shader/model.vert",
			"../final_project/shader/model.frag"
		);

		depthProgramID = LoadShadersFromFile(
			"../final_project/shader/depth.vert",
			"../final_project/shader/depth.frag"
		);

		gProgramID = LoadShadersFromFile(
			"../final_project/shader/model.vert",
			"../final_project/shader/gbuffer.frag"
		);
		g = lookupGeoIDs(gProgramID);

		if (programID == 0 || depthProgramID == 0) {
			std::cerr << "Failed to load shaders." << std::endl;
			return;
		}

		// Main shader uniforms
		mvpMatrixID = glGetUniformLocation(programID, "MVP");
		modelMatrixID = glGetUniformLocation(programID, "modelMatrix");
		normalMatrixID = glGetUniformLocation(programID, "normalMatrix");
		lightSpaceMatrixID = glGetUniformLocation(programID, "lightSpaceMVP");
		nodeMatrixID = glGetUniformLocation(programID, "nodeMatrix");

		shadowMapID = glGetUniformLocation(programID, "shadowMap");
		textureSamplerID = glGetUniformLocation(programID, "textureSampler");
		baseColorFactorID = glGetUniformLocation(programID, "baseColorFactor");
		alphaCutoffID = glGetUniformLocation(programID, "alphaCutoff");
		emissiveSamplerID = glGetUniformLocation(programID, "emissiveSampler");
		emissiveFactorID = glGetUniformLocation(programID, "emissiveFactor");
		emissiveStrengthID = glGetUniformLocation(programID, "emissiveStrength");

		lightDirectionID = glGetUniformLocation(programID, "lightDirection");
		lightIntensityID = glGetUniformLocation(programID, "lightIntensity");
		objectColorID = glGetUniformLocation(programID, "objectColor");

		// Depth shader uniforms
		depthMatrixID = glGetUniformLocation(depthProgramID, "MVP");
		depthNodeMatrixID = glGetUniformLocation(depthProgramID, "nodeMatrix");

		loaded = true;
	}

	void bindMesh(std::vector<PrimitiveObject> &primitiveObjects,
				tinygltf::Model &model, tinygltf::Mesh &mesh) {

		std::map<int, GLuint> vbos;
		for (size_t i = 0; i < model.bufferViews.size(); ++i) {
			const tinygltf::BufferView &bufferView = model.bufferViews[i];

			int target = bufferView.target;

			if (bufferView.target == 0) {
				continue;
			}

			const tinygltf::Buffer &buffer = model.buffers[bufferView.buffer];
			GLuint vbo;
			glGenBuffers(1, &vbo);
			glBindBuffer(target, vbo);
			glBufferData(target, bufferView.byteLength,
						&buffer.data.at(0) + bufferView.byteOffset, GL_STATIC_DRAW);

			vbos[i] = vbo;
		}

		// Each mesh can contain several primitives (or parts), each we need to
		// bind to an OpenGL vertex array object
		//std::cout << "Mesh primitives: " << mesh.primitives.size() << std::endl;
		for (size_t i = 0; i < mesh.primitives.size(); ++i) {

			tinygltf::Primitive primitive = mesh.primitives[i];
			tinygltf::Accessor indexAccessor = model.accessors[primitive.indices];

			GLuint vao;
			glGenVertexArrays(1, &vao);
			glBindVertexArray(vao);

			PrimitiveObject primitiveObject;
			primitiveObject.vao = vao;
			primitiveObject.texture = 0;

			for (auto &attrib : primitive.attributes) {
				tinygltf::Accessor accessor = model.accessors[attrib.second];
				int byteStride =
					accessor.ByteStride(model.bufferViews[accessor.bufferView]);
				glBindBuffer(GL_ARRAY_BUFFER, vbos[accessor.bufferView]);

				int size = 1;
				if (accessor.type != TINYGLTF_TYPE_SCALAR) {
					size = accessor.type;
				}

				// TODO: Remember to set the vaa index according to
				// the buffer in the vertex shader.
				int vaa = -1;
				std::cout << "Attrib: " << attrib.first << std::endl;
				if (attrib.first.compare("POSITION") == 0) vaa = 0;
				if (attrib.first.compare("TEXCOORD_0") == 0) vaa = 1;
				if (attrib.first.compare("NORMAL") == 0) vaa = 2;
				if (vaa > -1) {
					glEnableVertexAttribArray(vaa);
					glVertexAttribPointer(vaa, size, accessor.componentType,
										accessor.normalized ? GL_TRUE : GL_FALSE,
										byteStride, BUFFER_OFFSET(accessor.byteOffset));
				} else {
					std::cout << "vaa missing: " << attrib.first << std::endl;
				}
			}


			// Material: use the texture / colour of THIS primitive's material
			MaterialParams mp = getPrimitiveMaterial(model, primitive, textureCache, whiteTexture);
			primitiveObject.texture = mp.texture;
			primitiveObject.baseColor = mp.baseColor;
			primitiveObject.alphaCutoff = mp.alphaCutoff;
			primitiveObject.doubleSided = mp.doubleSided;
			primitiveObject.emissiveTexture = mp.emissiveTexture;
			primitiveObject.emissiveFactor = mp.emissiveFactor;

			// Record VAO for later use
			primitiveObject.vbos = vbos;
			primitiveObjects.push_back(primitiveObject);

			glBindVertexArray(0);
		}
	}


	void bindModelNodes(
		std::vector<PrimitiveObject>& primitiveObjects,
		tinygltf::Model& model,
		tinygltf::Node& node)
	{
		// Bind the mesh if this node contains one
		if (node.mesh >= 0 &&
			node.mesh < static_cast<int>(model.meshes.size()))
		{
			// Only bind each mesh once
			if (meshFirstPrimitive.find(node.mesh) ==
				meshFirstPrimitive.end())
			{
				meshFirstPrimitive[node.mesh] = primitiveObjects.size();

				bindMesh(
					primitiveObjects,
					model,
					model.meshes[node.mesh]
				);
			}
		}

		// Recursively visit child nodes
		for (int child : node.children) {
			bindModelNodes(
				primitiveObjects,
				model,
				model.nodes[child]
			);
		}
	}


	std::vector<PrimitiveObject> bindModel(tinygltf::Model &model) {
		std::vector<PrimitiveObject> primitiveObjects;

		meshFirstPrimitive.clear();

		const tinygltf::Scene &scene = model.scenes[model.defaultScene];
		for (size_t i = 0; i < scene.nodes.size(); ++i) {
			assert((scene.nodes[i] >= 0) && (scene.nodes[i] < model.nodes.size()));
			bindModelNodes(primitiveObjects, model, model.nodes[scene.nodes[i]]);
		}

		return primitiveObjects;
	}


	void drawMesh(
		const std::vector<PrimitiveObject>& primitiveObjects,
		tinygltf::Model& model,
		tinygltf::Mesh& mesh,
		size_t firstPrimitive)
	{
		for (size_t i = 0; i < mesh.primitives.size(); ++i)
		{
			const PrimitiveObject& obj =
				primitiveObjects[firstPrimitive + i];

			glBindVertexArray(obj.vao);

			tinygltf::Primitive primitive = mesh.primitives[i];
			tinygltf::Accessor indexAccessor =
				model.accessors[primitive.indices];

			glBindBuffer(
				GL_ELEMENT_ARRAY_BUFFER,
				obj.vbos.at(indexAccessor.bufferView)
			);

			// Model texture uses texture unit 1 (main pass only, the depth program has no material)
			if (mainPass) {
				glActiveTexture(GL_TEXTURE1);
				glBindTexture(GL_TEXTURE_2D, obj.texture);
				glUniform4fv(baseColorFactorID, 1, glm::value_ptr(obj.baseColor));
				glUniform1f(alphaCutoffID, obj.alphaCutoff);

				// Emissive texture uses texture unit 2
				glActiveTexture(GL_TEXTURE2);
				glBindTexture(GL_TEXTURE_2D, obj.emissiveTexture);
				glUniform3fv(emissiveFactorID, 1, glm::value_ptr(obj.emissiveFactor));
				glActiveTexture(GL_TEXTURE0);
			}
			else if (geomPass) {
				// The G-buffer only needs the alpha of the material, for the cut-outs
				glActiveTexture(GL_TEXTURE1);
				glBindTexture(GL_TEXTURE_2D, obj.texture);
				glUniform4fv(g.baseColor, 1, glm::value_ptr(obj.baseColor));
				glUniform1f(g.alpha, obj.alphaCutoff);
				glActiveTexture(GL_TEXTURE0);
			}

			// Double-sided materials (leaves, thin cloth) must not be back-face culled
			GLboolean cullWasOn = glIsEnabled(GL_CULL_FACE);
			if (obj.doubleSided) glDisable(GL_CULL_FACE);

			glDrawElements(
				primitive.mode,
				indexAccessor.count,
				indexAccessor.componentType,
				BUFFER_OFFSET(indexAccessor.byteOffset)
			);

			if (obj.doubleSided && cullWasOn) glEnable(GL_CULL_FACE);

			glBindVertexArray(0);
		}
	}



	void drawModelNodes(
		const std::vector<PrimitiveObject>& primitiveObjects,
		tinygltf::Model& model,
		int nodeIndex)
	{
		tinygltf::Node& node = model.nodes[nodeIndex];

		// Get this node's global transformation
		glm::mat4 nodeMatrix =
			nodeGlobalTransforms[nodeIndex];

		// Send transformation to the currently active shader
		glUniformMatrix4fv(
			activeNodeMatrixID,
			1,
			GL_FALSE,
			glm::value_ptr(nodeMatrix)
		);

		// Draw the mesh attached to this node
		if (node.mesh >= 0 &&
			node.mesh < static_cast<int>(model.meshes.size()))
		{
			drawMesh(
				primitiveObjects,
				model,
				model.meshes[node.mesh],
				meshFirstPrimitive.at(node.mesh)
			);
		}

		// Visit all child nodes
		for (int child : node.children) {
			drawModelNodes(
				primitiveObjects,
				model,
				child
			);
		}
	}

	void drawModel(const std::vector<PrimitiveObject>& primitiveObjects,
				tinygltf::Model &model) {
		// Draw all nodes
		const tinygltf::Scene &scene = model.scenes[model.defaultScene];
		for (size_t i = 0; i < scene.nodes.size(); ++i) {
			drawModelNodes(primitiveObjects, model, scene.nodes[i]);
		}
	}

	// Set up the program and the per-pass state once, then call drawInstance() for every copy.
	// pass 1 = depth from the light (shadow map), pass 2 = lit scene from the camera
	void beginPass(int pass, GLuint shadowTexture, glm::vec3 lightDir)
	{
		if (!loaded) return;

		geomPass = (pass == 3);

		if (pass == 1)
		{
			glUseProgram(depthProgramID);
			mainPass = false;
			activeNodeMatrixID = depthNodeMatrixID;
		}
		else if (pass == 3)
		{
			glUseProgram(gProgramID);
			mainPass = false;
			activeNodeMatrixID = g.node;
			glUniformMatrix4fv(g.view, 1, GL_FALSE, &currentView[0][0]);
			glUniform1i(g.texture, 1);
		}
		else
		{
			glUseProgram(programID);
			setFog(programID);
			setLanterns(programID);
			setAO(programID);
			mainPass = true;
			activeNodeMatrixID = nodeMatrixID;

			glUniform3fv(lightDirectionID, 1, &lightDir[0]);
			glUniform3fv(lightIntensityID, 1, &lightIntensity[0]);
			glUniform3f(objectColorID, 1.0f, 1.0f, 1.0f);

			// Shadow map: texture unit 0
			glActiveTexture(GL_TEXTURE0);
			glBindTexture(GL_TEXTURE_2D, shadowTexture);
			glUniform1i(shadowMapID, 0);

			// Model texture: texture unit 1
			glUniform1i(textureSamplerID, 1);

			// Emissive texture: texture unit 2 (bound per primitive in drawMesh)
			glUniform1i(emissiveSamplerID, 2);
			glUniform1f(emissiveStrengthID, emissiveStrength);
		}
	}

	// Draw one copy of the asset. 'placement' puts it in the world (translation, yaw, scale);
	// the asset's baseScale is applied on top. Call beginPass() first, with the same pass.
	void drawInstance(const glm::mat4 &vp, const glm::mat4 &lightVP, const glm::mat4 &placement)
	{
		if (!loaded) return;

		glm::mat4 modelMatrix = glm::scale(placement, glm::vec3(baseScale));
		glm::mat4 lightMVP = lightVP * modelMatrix;

		if (geomPass)
		{
			glm::mat4 mvp = vp * modelMatrix;
			glm::mat3 normalMatrix = glm::transpose(glm::inverse(glm::mat3(modelMatrix)));

			glUniformMatrix4fv(g.mvp, 1, GL_FALSE, &mvp[0][0]);
			glUniformMatrix4fv(g.model, 1, GL_FALSE, &modelMatrix[0][0]);
			glUniformMatrix3fv(g.normal, 1, GL_FALSE, &normalMatrix[0][0]);
		}
		else if (!mainPass)
		{
			glUniformMatrix4fv(depthMatrixID, 1, GL_FALSE, &lightMVP[0][0]);
		}
		else
		{
			glm::mat4 mvp = vp * modelMatrix;
			glm::mat3 normalMatrix = glm::transpose(glm::inverse(glm::mat3(modelMatrix)));

			glUniformMatrix4fv(mvpMatrixID, 1, GL_FALSE, &mvp[0][0]);
			glUniformMatrix4fv(modelMatrixID, 1, GL_FALSE, &modelMatrix[0][0]);
			glUniformMatrix3fv(normalMatrixID, 1, GL_FALSE, &normalMatrix[0][0]);
			glUniformMatrix4fv(lightSpaceMatrixID, 1, GL_FALSE, &lightMVP[0][0]);
		}

		drawModel(primitiveObjects, model);
	}

	void cleanup()
	{
		if (!loaded) return;
		std::set<GLuint> buffers;
		for (const PrimitiveObject& obj : primitiveObjects)
		{
			glDeleteVertexArrays(1, &obj.vao);
			for (const auto& vbo : obj.vbos)
			{
				buffers.insert(vbo.second);
			}
		}
		for (GLuint buffer : buffers)
		{
			glDeleteBuffers(1, &buffer);
		}
		for (auto &kv : textureCache) glDeleteTextures(1, &kv.second);
		if (whiteTexture) glDeleteTextures(1, &whiteTexture);
		glDeleteProgram(programID);
		glDeleteProgram(depthProgramID);
		glDeleteProgram(gProgramID);
	}
};


// ---------------------------------------------------------------------------
// Props: placed copies of assets. A cell generator will produce these for the infinite scene.
// ---------------------------------------------------------------------------
enum AssetType { ASSET_PINE, ASSET_LANTERN, ASSET_ROCK, ASSET_CLOVER, ASSET_GRASS, ASSET_FERN, ASSET_MUSHROOM, ASSET_COUNT };

// Every glTF that is loaded. Models with the same type are variants of each other: the generator picks one at
// random for every prop, so the forest does not repeat itself. The second number is the scale that brings the file to
// its size in the world, and can be different for every model. A file that is missing is skipped (it is reported when
// the program starts) and the generator uses the variants that did load.
struct ModelDef { int type; const char *file; float baseScale; };
static const ModelDef kModels[] = {
	{ ASSET_PINE,     "../final_project/model/Pine/Pine_1.gltf", 50.0f },
	{ ASSET_PINE,     "../final_project/model/Pine/Pine_2.gltf", 50.0f },
	{ ASSET_PINE,     "../final_project/model/Pine/Pine_3.gltf", 50.0f },
	{ ASSET_PINE,     "../final_project/model/Pine/Pine_4.gltf", 50.0f },
	{ ASSET_PINE,     "../final_project/model/Pine/Pine_5.gltf", 50.0f },
	{ ASSET_LANTERN,  "../final_project/model/Lantern/Lantern.gltf", 10.0f },
	{ ASSET_ROCK,     "../final_project/model/Rock/Rock_Medium_1.gltf", 20.0f },
	{ ASSET_ROCK,     "../final_project/model/Rock/Rock_Medium_2.gltf", 20.0f },
	{ ASSET_ROCK,     "../final_project/model/Rock/Rock_Medium_3.gltf", 20.0f },
	{ ASSET_MUSHROOM, "../final_project/model/Foliage/Mushroom_Common.gltf", 80.0f },
	{ ASSET_GRASS,    "../final_project/model/Foliage/Grass_Common_Tall.gltf", 50.0f },
	{ ASSET_GRASS,    "../final_project/model/Foliage/Grass_Common_Short.gltf", 50.0f },
	{ ASSET_FERN,     "../final_project/model/Foliage/Fern_1.gltf", 50.0f },
	{ ASSET_CLOVER,   "../final_project/model/Foliage/Clover_1.gltf", 50.0f },
	{ ASSET_CLOVER,   "../final_project/model/Foliage/Clover_2.gltf", 50.0f },
};
static const int kModelCount = (int)(sizeof(kModels) / sizeof(kModels[0]));

// Filled in main() once the models are loaded
static std::vector<glm::vec3> modelSize(kModelCount, glm::vec3(50.0f));	// width, height, depth in world units, for the spacing
static std::vector<glm::vec3> modelBoundsMin(kModelCount, glm::vec3(-25.0f, 0.0f, -25.0f));	// the box around each model (world units, before the instance's scale), for the ray tracer
static std::vector<glm::vec3> modelBoundsMax(kModelCount, glm::vec3(25.0f, 50.0f, 25.0f));
static std::vector<int> typeSlots[ASSET_COUNT];							// for each type: the indices (into kModels) of the models that loaded

struct PropInstance {
	int type;				// AssetType
	int slot;				// which model: index into kModels
	glm::vec3 position;
	float yaw;				// rotation about the Y axis, radians
	float scale;			// uniform multiplier on the model's baseScale
};

// A stag that a cell asks for. What it does (eat, walk) is decided by StagBehaviour, further down.
struct StagSpawn {
	int cx, cz;				// the cell it belongs to
	glm::vec2 position;		// the middle of its clearing
	float yaw;
};

static glm::mat4 placementMatrix(const PropInstance &p) {
	glm::mat4 m = glm::translate(glm::mat4(1.0f), p.position);
	m = glm::rotate(m, p.yaw, glm::vec3(0.0f, 1.0f, 0.0f));
	return glm::scale(m, glm::vec3(p.scale));
}

// Draw every prop, grouped by model so each model's program and light state is set once per pass
static void drawProps(Model *models, const std::vector<PropInstance> &props,
					  const glm::mat4 &vp, const glm::mat4 &lightVP,
					  int pass, GLuint shadowTexture, const glm::vec3 &lightDir)
{
	for (int m = 0; m < kModelCount; ++m) {
		bool begun = false;
		for (const PropInstance &p : props) {
			if (p.slot != m) continue;
			if (!begun) {
				models[m].beginPass(pass, shadowTexture, lightDir);
				begun = true;
			}
			models[m].drawInstance(vp, lightVP, placementMatrix(p));
		}
	}
}

// ---------------------------------------------------------------------------
// Infinite scene. The world is a grid of square cells. Everything in a cell comes from a hash of its
// integer coordinates, so a cell always looks the same and nothing has to be stored or recycled:
// when the camera enters a new cell the cells around it are simply generated again.
// ---------------------------------------------------------------------------
static const float cellSize = 900.0f;			// world units. Big enough for a very large pond and a clearing
static const int cellRadius = 3;				// R: cells loaded around the camera in each direction (7 x 7 cells)
												// fogEnd must stay <= (cellRadius - 1) * cellSize, so nothing pops in
static const uint32_t worldSeed = 1337u;		// change it for a different world

// Density and spacing tuning. Spacing comes from the real size of each asset (measured from its glTF when
// it loads, see modelSize), so these numbers do not depend on the units of the model files.
static const float treeSpacing = 0.8f;			// distance between tree centres in units of "both crown radii": 1 = crowns just touch
static const float edgeFraction = 0.7f;			// how much of its crown an instance may hang over the edge of its cell (cells do not see each other)
static const float propSpacing = 1.2f;			// the same for everything else (rocks, plants, lanterns)
static const int treeAttempts = 80;				// placement attempts per cell. The spacing rule and the forest density (below)
static const int mushroomAttempts = 12;			// (the attempts are upper limits, the spacing rule rejects some of them)

// Ground cover grows in patches: a small group of grass, clover, ferns and rocks in the same spot, instead of
// single plants spread over the whole cell. A patch is a disc, and its members are placed inside it.
static const int patchesMin = 8;				// patches per cell (random between the two)
static const int patchesMax = 16;
static const float patchRadiusMin = 60.0f;		// world units
static const float patchRadiusMax = 110.0f;
static const int patchMembersMin = 12;			// placement attempts per patch
static const int patchMembersMax = 20;
static const float patchSpacing = 0.3f;		// spacing between two members of a patch: small, so the plants overlap into a thicket
static const float pondChance = 0.45f;			// chance that a cell has a pond
static const float pondRadiusMin = 220.0f;		// world units, before the shoreline wobble. A pond has to fit in its cell:
static const float pondRadiusMax = 320.0f;		// 1.25 * radius must stay below half a cell
static const float lanternChance = 0.4f;
static const float pondLanternChance = 0.5f;	// chance that a pond has a lantern on its bank

// Open areas. A smooth noise over the whole world says how much forest there is at any point:
// 1 = full forest, 0 = open meadow. It depends only on the position, so it needs no cell to know its neighbours
// and the world stays seamless. Where it is low, trees are rare and rocks and grass thin out.
static const float clearingScale = 1100.0f;		// world units: roughly the size of one open area. Bigger = fewer, larger clearings
static const float clearingLow = 0.38f;			// the noise value below which it is completely open
static const float clearingHigh = 0.56f;		// ... and above which it is full forest. Raise both for more open ground

// Stags. Some cells have a stag, standing in a clearing of its own: nothing else is generated inside it.
// The cell in front of the start camera always has one (at kStagStartPosition), so there is one to see at the start.
static const float stagChance = 0.25f;			// chance that a cell has a stag. Some fail (no room next to a pond), so it is about one in every 7 cells
static const float kStagClearingRadius = 220.0f;
static const int kStagStartCellX = -1, kStagStartCellZ = -1;
static const glm::vec2 kStagStartPosition(-300.0f, -300.0f);

// Small props are not drawn beyond the distance where the fog hides them completely (fogEnd plus this margin,
// see buildDrawLists), so they never pop in or out of view. Pines and lanterns are always drawn, they are big
// and the lanterns glow through the fog.
static const bool kCullBeyondFog[ASSET_COUNT] = { false, false, true, true, true, true, true };
static const float kFogCullMargin = 100.0f;
// Only larger props are drawn into the shadow map
static const bool kCastsShadow[ASSET_COUNT] = { true, true, true, false, false, false, false };

static float rand01(std::mt19937 &rng) {
	return (rng() >> 8) * (1.0f / 16777216.0f);
}

static float randRange(std::mt19937 &rng, float lo, float hi) {
	return lo + (hi - lo) * rand01(rng);
}

// Value noise: a random number at every integer point of the plane, smoothly blended in between
static float hashPoint(int x, int z) {
	uint32_t h = (uint32_t)x * 374761393u + (uint32_t)z * 668265263u + worldSeed * 2246822519u;
	h = (h ^ (h >> 13)) * 1274126177u;
	h ^= h >> 16;
	return (h & 0xFFFFFFu) * (1.0f / 16777216.0f);
}
static float valueNoise(float x, float z) {
	float fx = floor(x), fz = floor(z);
	int ix = (int)fx, iz = (int)fz;
	float tx = glm::smoothstep(0.0f, 1.0f, x - fx), tz = glm::smoothstep(0.0f, 1.0f, z - fz);
	float a = glm::mix(hashPoint(ix, iz),     hashPoint(ix + 1, iz),     tx);
	float b = glm::mix(hashPoint(ix, iz + 1), hashPoint(ix + 1, iz + 1), tx);
	return glm::mix(a, b, tz);
}

// 1 = forest, 0 = open meadow, at a world position (xz). Two noise scales, so the open areas are not just round blobs.
static float forestDensity(const glm::vec2 &p) {
	float n = 0.65f * valueNoise(p.x / clearingScale, p.y / clearingScale)
			+ 0.35f * valueNoise(p.x / (0.37f * clearingScale) + 17.0f, p.y / (0.37f * clearingScale) + 43.0f);
	return glm::smoothstep(clearingLow, clearingHigh, n);
}

// Chance that a placement attempt of this type is kept at p. Trees need forest, rocks and grass are only thinned.
static float keepChance(int type, const glm::vec2 &p) {
	float d = forestDensity(p);
	switch (type) {
		case ASSET_PINE:     return d;
		case ASSET_MUSHROOM: return d;
		case ASSET_FERN:
		case ASSET_ROCK:     return 0.35f + 0.65f * d;
		case ASSET_GRASS:
		case ASSET_CLOVER:   return 0.25f + 0.75f * d;
		default:             return 1.0f;
	}
}

// Random point inside a cell, at least 'margin' from its edges
static glm::vec2 randPointInCell(std::mt19937 &rng, const glm::vec2 &cellMin, float margin) {
	float x = randRange(rng, margin, cellSize - margin);
	float z = randRange(rng, margin, cellSize - margin);
	return cellMin + glm::vec2(x, z);
}

// Generate one cell. Everything stays inside the cell, so cells do not depend on each other.
// Placement is "dart throwing": pick a random spot and keep it only if it has enough room.
static void generateCell(int cx, int cz, std::vector<PropInstance> &props, std::vector<PondInstance> &ponds, std::vector<StagSpawn> &stags)
{
	std::seed_seq seed{ (uint32_t)cx, (uint32_t)cz, worldSeed };
	std::mt19937 rng(seed);

	const glm::vec2 cellMin(cx * cellSize, cz * cellSize);
	const glm::vec2 cellCentre = cellMin + glm::vec2(0.5f * cellSize);
	const float twoPi = glm::two_pi<float>();

	// The stag of this cell, if it has one. The start cell has it fixed, the others get it after their pond (below).
	bool hasStag = (cx == kStagStartCellX && cz == kStagStartCellZ);
	glm::vec2 stagCentre = kStagStartPosition;
	float stagYaw = glm::radians(60.0f);
	auto inClearing = [&](const glm::vec2 &p, float pad) {
		return hasStag && glm::distance(p, stagCentre) < kStagClearingRadius + pad;
	};
	auto insideCell = [&](const glm::vec2 &p, float margin) {
		return p.x >= cellMin.x + margin && p.x <= cellMin.x + cellSize - margin &&
			   p.y >= cellMin.y + margin && p.y <= cellMin.y + cellSize - margin;
	};

	// --- Pond: at most one per cell. Cell (0, 0) always has one, next to the start camera. ---
	float pondRoll = rand01(rng);
	bool hasPond = (cx == 0 && cz == 0) || pondRoll < pondChance;
	glm::vec2 pondCentre(0.0f);
	float pondRadius = 0.0f;
	if (hasPond) {
		pondRadius = randRange(rng, pondRadiusMin, pondRadiusMax);
		float extent = pondRadius * 1.25f;						// the shoreline wobble reaches about 1.21 x radius
		float jitter = glm::max(0.0f, 0.5f * cellSize - extent - 5.0f);
		float jx = randRange(rng, -jitter, jitter);
		float jz = randRange(rng, -jitter, jitter);
		float phase = randRange(rng, 0.0f, twoPi);
		pondCentre = cellCentre + glm::vec2(jx, jz);
		if (inClearing(pondCentre, extent)) {
			hasPond = false;
		} else {
			ponds.push_back({ glm::vec3(pondCentre.x, pondY, pondCentre.y), pondRadius, phase });
		}
	}

	// A stag in some cells: its clearing has to fit inside the cell and stay out of the pond
	if (!hasStag && rand01(rng) < stagChance) {
		for (int i = 0; i < 20; ++i) {
			glm::vec2 p = randPointInCell(rng, cellMin, kStagClearingRadius + 10.0f);
			if (hasPond && glm::distance(p, pondCentre) < pondRadius * 1.25f + kStagClearingRadius) continue;
			hasStag = true;
			stagCentre = p;
			stagYaw = randRange(rng, 0.0f, twoPi);
			break;
		}
	}
	if (hasStag) stags.push_back({ cx, cz, stagCentre, stagYaw });

	// What has been placed in this cell so far, for the spacing rule
	struct Placed { glm::vec2 p; int type; float crown; float block; bool inPatch; };
	std::vector<Placed> placed;

	// Pick one of the loaded variants of a type at random (-1 if none loaded)
	auto pickSlot = [&](int type) {
		const std::vector<int> &slots = typeSlots[type];
		if (slots.empty()) return -1;
		return slots[std::min((int)(rand01(rng) * slots.size()), (int)slots.size() - 1)];
	};

	// crown = how far an instance spreads, block = how much ground it keeps free around its centre.
	// Plants may grow under a tree's crown, so for a tree only the trunk (30% of the crown) blocks them.
	// Both come from the size of the chosen model, so the variants are spaced by their own size.
	auto crownRadius = [&](int slot, float scale) {
		return 0.5f * std::max(modelSize[slot].x, modelSize[slot].z) * scale;
	};
	auto blockRadius = [&](int type, int slot, float scale) {
		float r = crownRadius(slot, scale);
		if (type == ASSET_PINE) return 0.3f * r;		// only the trunk
		if (type == ASSET_LANTERN) return 0.2f * r;		// only the pole, the arm and lantern hang in the air
		return r;
	};

	// Add an instance if it has room: inside the cell (the whole crown, so cells never overlap each other),
	// outside the clearing and the water, and far enough from everything already placed.
	// 'natural' placements also have to pass the forest density: no trees in a meadow.
	auto tryPlace = [&](int type, int slot, const glm::vec2 &p, float scale, bool avoidPond, bool natural, bool inPatch = false) {
		if (slot < 0) return false;
		float crown = crownRadius(slot, scale);
		float block = blockRadius(type, slot, scale);
		// A lantern's arm only reaches about 60 units from its pole, much less than its "crown" (half the largest size)
		float edge = (type == ASSET_LANTERN) ? 40.0f : std::min(edgeFraction * crown, 0.35f * cellSize);
		if (!insideCell(p, edge)) return false;
		if (inClearing(p, block)) return false;
		if (avoidPond && hasPond && glm::distance(p, pondCentre) < pondRadius * 1.25f + block) return false;
		if (natural && rand01(rng) > keepChance(type, p)) return false;
		for (const Placed &o : placed) {
			// two members of a patch may overlap (that is what makes it a thicket), anything else keeps its distance
			float need = (type == ASSET_PINE && o.type == ASSET_PINE)
				? (crown + o.crown) * treeSpacing
				: (block + o.block) * ((inPatch && o.inPatch) ? patchSpacing : propSpacing);
			if (glm::distance(p, o.p) < need) return false;
		}
		placed.push_back({ p, type, crown, block, inPatch });
		float yaw = randRange(rng, 0.0f, twoPi);
		props.push_back({ type, slot, glm::vec3(p.x, 0.0f, p.y), yaw, scale });
		return true;
	};

	// One placement attempt at a random spot in the cell, with a random variant of the type
	auto attempt = [&](int type, float scaleLo, float scaleHi) {
		int slot = pickSlot(type);
		if (slot < 0) return;
		float scale = randRange(rng, scaleLo, scaleHi);
		float margin = std::min(edgeFraction * crownRadius(slot, scale), 0.35f * cellSize);
		glm::vec2 p = randPointInCell(rng, cellMin, margin);
		tryPlace(type, slot, p, scale, true, true);
	};

	// A lantern on the bank of the pond, so its light and glow are reflected in the water. It goes first, so the
	// trees are placed around it. The pond next to the start camera (cell 0, 0) always has one.
	if (hasPond && ((cx == 0 && cz == 0) || rand01(rng) < pondLanternChance)) {
		for (int i = 0; i < 24; ++i) {
			float a = randRange(rng, 0.0f, twoPi);
			float r = pondRadius * 1.25f + randRange(rng, 25.0f, 50.0f);
			if (tryPlace(ASSET_LANTERN, pickSlot(ASSET_LANTERN), pondCentre + r * glm::vec2(cos(a), sin(a)), 1.0f, false, false)) break;
		}
	}

	// Trees first, so everything else is placed around them
	for (int i = 0; i < treeAttempts; ++i)  attempt(ASSET_PINE, 0.8f, 1.3f);

	// Ground cover in patches. The centre stays far enough from the cell edge that the whole patch fits inside
	// the cell, so a patch is never cut off at the border with the next cell.
	int patchCount = patchesMin + (int)(rand01(rng) * (patchesMax - patchesMin + 1));
	for (int k = 0; k < patchCount; ++k) {
		float patchRadius = randRange(rng, patchRadiusMin, patchRadiusMax);
		glm::vec2 patchCentre = randPointInCell(rng, cellMin, patchRadius + 40.0f);
		float d = forestDensity(patchCentre);

		// What the patch is made of. Ferns like the forest, grass likes open ground: the weights follow the
		// forest density at the centre of the patch. Every patch still has all of them.
		float wGrass = 0.40f - 0.20f * d;
		float wClover = 0.20f;
		float wFern = 0.10f + 0.30f * d;
		float wRock = 0.10f;
		float total = wGrass + wClover + wFern + wRock;

		int members = patchMembersMin + (int)(rand01(rng) * (patchMembersMax - patchMembersMin + 1));
		for (int i = 0; i < members; ++i) {
			float roll = rand01(rng) * total;
			int type = ASSET_ROCK;
			if      (roll < wGrass)                   type = ASSET_GRASS;
			else if (roll < wGrass + wClover)         type = ASSET_CLOVER;
			else if (roll < wGrass + wClover + wFern) type = ASSET_FERN;

			// Distance from the centre = radius x a random number: the members crowd towards the middle
			// and thin out at the edge, so the patch has a soft border.
			float a = randRange(rng, 0.0f, twoPi);
			float r = patchRadius * rand01(rng);
			float scale = (type == ASSET_ROCK) ? randRange(rng, 0.6f, 1.2f) : randRange(rng, 0.8f, 1.3f);
			tryPlace(type, pickSlot(type), patchCentre + r * glm::vec2(cos(a), sin(a)), scale, true, false, true);
		}
	}

	// Mushrooms, usually at the foot of a tree
	std::vector<Placed> trees;
	for (const Placed &o : placed) if (o.type == ASSET_PINE) trees.push_back(o);
	for (int i = 0; i < mushroomAttempts; ++i) {
		if (trees.empty()) {
			attempt(ASSET_MUSHROOM, 0.8f, 1.3f);
			continue;
		}
		int t = std::min((int)(rand01(rng) * trees.size()), (int)trees.size() - 1);
		float a = randRange(rng, 0.0f, twoPi);
		float r = trees[t].crown * randRange(rng, 0.35f, 0.8f);
		float scale = randRange(rng, 0.8f, 1.3f);
		tryPlace(ASSET_MUSHROOM, pickSlot(ASSET_MUSHROOM), trees[t].p + r * glm::vec2(cos(a), sin(a)), scale, true, false);
	}

	// A lantern now and then
	float lanternRoll = rand01(rng);
	glm::vec2 lanternPos = randPointInCell(rng, cellMin, 30.0f);
	if (lanternRoll < lanternChance) {
		tryPlace(ASSET_LANTERN, pickSlot(ASSET_LANTERN), lanternPos, 1.0f, true, false);
	}
}

// Generate all cells within cellRadius of the camera's cell
static void loadCells(int camCellX, int camCellZ, std::vector<PropInstance> &props, std::vector<PondInstance> &ponds, std::vector<StagSpawn> &stags)
{
	props.clear();
	ponds.clear();
	stags.clear();
	for (int dz = -cellRadius; dz <= cellRadius; ++dz) {
		for (int dx = -cellRadius; dx <= cellRadius; ++dx) {
			generateCell(camCellX + dx, camCellZ + dz, props, ponds, stags);
		}
	}
}

// Every frame: decide what is actually drawn from the loaded cells.
//  - small props (rocks, plants) are not drawn beyond cullDistance. That is where the fog has hidden them
//    completely, so they just stop being drawn, nothing shrinks or pops
//  - the shadow list only has larger props inside the shadow box, including ones behind the camera
//  - the main list also skips far props that are clearly behind the camera
static void buildDrawLists(const std::vector<PropInstance> &world, const glm::vec3 &eye, const glm::vec3 &forward,
						   const glm::mat4 &lightView, float cullDistance,
						   std::vector<PropInstance> &visible, std::vector<PropInstance> &shadowCasters)
{
	visible.clear();
	shadowCasters.clear();

	for (const PropInstance &p : world) {
		glm::vec3 toProp = p.position - eye;
		float dist = glm::length(glm::vec2(toProp.x, toProp.z));

		if (kCullBeyondFog[p.type] && dist > cullDistance) continue;

		// The shadow box is long along the ground towards the moon (about 1800 units), so test in light space
		glm::vec4 l = lightView * glm::vec4(p.position, 1.0f);
		if (kCastsShadow[p.type] && fabs(l.x) < shadowExtent + 100.0f && fabs(l.y) < shadowExtent + 100.0f) {
			shadowCasters.push_back(p);
		}

		// Far and clearly behind the camera: skip. Nothing near the camera is ever skipped.
		if (dist > 400.0f && glm::dot(glm::normalize(toProp), forward) < -0.3f) continue;

		visible.push_back(p);
	}
}

// Every frame: the lights are the lanterns nearest to the camera. A lantern far away has no light left
// (it is zero beyond lanternRange), so the nearest few are all that is ever needed and nothing pops.
static void gatherLanternLights(const std::vector<PropInstance> &world, const Model *models, const glm::vec3 &eye)
{
	struct Candidate { float d2; glm::vec3 pos; };
	std::vector<Candidate> found;
	for (const PropInstance &p : world) {
		if (p.type != ASSET_LANTERN) continue;
		const Model &lantern = models[p.slot];
		// The light sits at the lantern's glass: the asset's light position, scaled and placed like the lantern
		glm::mat4 m = glm::scale(placementMatrix(p), glm::vec3(lantern.baseScale));
		glm::vec3 pos = glm::vec3(m * glm::vec4(lantern.lightLocal, 1.0f));
		found.push_back({ glm::dot(pos - eye, pos - eye), pos });
	}
	std::sort(found.begin(), found.end(), [](const Candidate &a, const Candidate &b) { return a.d2 < b.d2; });

	lanternLights.clear();
	for (size_t i = 0; i < found.size() && (int)i < maxLanternLights; ++i)
		lanternLights.push_back(found[i].pos);
}

struct MyBot {
	// Shader variable IDs (main pass)
	GLuint mvpMatrixID;
	GLuint modelMatrixID;
	GLuint normalMatrixID;
	GLuint lightSpaceMatrixID;
	GLuint jointMatricesID;
	GLuint nodeMatrixID;
	GLuint skinnedID;
	GLuint shadowMapID;
	GLuint lightDirectionID;
	GLuint lightIntensityID;
	GLuint objectColorID;
	GLuint programID;
	GLint textureSamplerID = -1;
	GLint baseColorFactorID = -1;
	GLint alphaCutoffID = -1;
	bool mainPass = false;		// true while drawing with the lit program
	GLuint gProgramID = 0;		// SSAO geometry pass: bot.vert + gbuffer.frag
	GeoIDs g;
	bool geomPass = false;		// true while drawing into the G-buffer
	std::map<int, GLuint> textureCache;
	GLuint whiteTexture = 0;

	// Shader variable IDs (shadow / depth pass, lab 3 style)
	GLuint depthProgramID;
	GLuint depthMatrixID;
	GLuint depthJointMatricesID;
	GLuint depthNodeMatrixID;
	GLuint depthSkinnedID;

	// Uniform locations of whichever pass is being drawn
	GLint activeNodeMatrixID = -1;
	GLint activeSkinnedID = -1;

	tinygltf::Model model;
	bool loaded = false;

	// The stag has more than one mesh, so remember where each mesh starts in primitiveObjects
	std::map<int, size_t> meshFirstPrimitive;

	// Global transform of every node (used for meshes that are not skinned, e.g. the horns)
	std::vector<glm::mat4> nodeGlobalTransforms;

	// Each VAO corresponds to each mesh primitive in the GLTF model
	struct PrimitiveObject {
		GLuint vao;
		std::map<int, GLuint> vbos;
		GLuint texture = 0;
		glm::vec4 baseColor = glm::vec4(1.0f);
		float alphaCutoff = 0.0f;
		bool doubleSided = false;
	};
	std::vector<PrimitiveObject> primitiveObjects;

	// Skinning
	struct SkinObject {
		// Transforms the geometry into the space of the respective joint
		std::vector<glm::mat4> inverseBindMatrices;

		// Transforms the geometry following the movement of the joints
		std::vector<glm::mat4> globalJointTransforms;

		// Combined transforms
		std::vector<glm::mat4> jointMatrices;
	};
	std::vector<SkinObject> skinObjects;

	// Animation
	struct SamplerObject {
		std::vector<float> input;
		std::vector<glm::vec4> output;
		int interpolation;
	};
	struct ChannelObject {
		int sampler;
		std::string targetPath;
		int targetNode;
	};
	struct AnimationObject {
		std::vector<SamplerObject> samplers;	// Animation data
	};
	std::vector<AnimationObject> animationObjects;

	glm::mat4 getNodeTransform(const tinygltf::Node& node) {
		glm::mat4 transform(1.0f);

		if (node.matrix.size() == 16) {
			transform = glm::make_mat4(node.matrix.data());
		} else {
			if (node.translation.size() == 3) {
				transform = glm::translate(transform, glm::vec3(node.translation[0], node.translation[1], node.translation[2]));
			}
			if (node.rotation.size() == 4) {
				glm::quat q(node.rotation[3], node.rotation[0], node.rotation[1], node.rotation[2]);
				transform *= glm::mat4_cast(q);
			}
			if (node.scale.size() == 3) {
				transform = glm::scale(transform, glm::vec3(node.scale[0], node.scale[1], node.scale[2]));
			}
		}
		return transform;
	}

	void computeLocalNodeTransform(const tinygltf::Model& model,
		int nodeIndex,
		std::vector<glm::mat4> &localTransforms)
	{
		// ---------------------------------------
		// TODO: your code here
		// ---------------------------------------
		localTransforms[nodeIndex] = getNodeTransform(model.nodes[nodeIndex]);
		for (int child: model.nodes[nodeIndex].children) {
			computeLocalNodeTransform(model, child, localTransforms);
		}
	}

	void computeGlobalNodeTransform(const tinygltf::Model& model,
		const std::vector<glm::mat4> &localTransforms,
		int nodeIndex, const glm::mat4& parentTransform,
		std::vector<glm::mat4> &globalTransforms)
	{
		// ----------------------------------------
		// TODO: your code here
		// ----------------------------------------
		globalTransforms[nodeIndex] = parentTransform * localTransforms[nodeIndex];
		for (int child : model.nodes[nodeIndex].children) {
			computeGlobalNodeTransform(model, localTransforms, child, globalTransforms[nodeIndex], globalTransforms);
		}
	}

	std::vector<SkinObject> prepareSkinning(const tinygltf::Model &model) {
		std::vector<SkinObject> skinObjects;

		// In our Blender exporter, the default number of joints that may influence a vertex is set to 4, just for convenient implementation in shaders.

		for (size_t i = 0; i < model.skins.size(); i++) {
			SkinObject skinObject;

			const tinygltf::Skin &skin = model.skins[i];

			// Read inverseBindMatrices
			const tinygltf::Accessor &accessor = model.accessors[skin.inverseBindMatrices];
			assert(accessor.type == TINYGLTF_TYPE_MAT4);
			const tinygltf::BufferView &bufferView = model.bufferViews[accessor.bufferView];
			const tinygltf::Buffer &buffer = model.buffers[bufferView.buffer];
			const float *ptr = reinterpret_cast<const float *>(
            	buffer.data.data() + accessor.byteOffset + bufferView.byteOffset);

			skinObject.inverseBindMatrices.resize(accessor.count);
			for (size_t j = 0; j < accessor.count; j++) {
				float m[16];
				memcpy(m, ptr + j * 16, 16 * sizeof(float));
				skinObject.inverseBindMatrices[j] = glm::make_mat4(m);
			}

			assert(skin.joints.size() == accessor.count);

			skinObject.globalJointTransforms.resize(skin.joints.size());
			skinObject.jointMatrices.resize(skin.joints.size());

			// ----------------------------------------------
			// TODO: your code here to compute joint matrices
			// ----------------------------------------------
			// joint matrices --> globalTransform and InverseBind matrices
			// globalJointTransforms
			// inverseBindMatrices
			// Start from every scene root (not just the first joint), so the parents of the
			// skeleton are included and the inverse bind matrices line up
			const tinygltf::Scene &scene = model.scenes[model.defaultScene];
			std::vector<glm::mat4> localNodeTransforms(model.nodes.size(), glm::mat4(1.0f));
			std::vector<glm::mat4> globalNodeTransforms(model.nodes.size(), glm::mat4(1.0f));
			for (int root : scene.nodes) {
				computeLocalNodeTransform(model, root, localNodeTransforms);
			}
			for (int root : scene.nodes) {
				computeGlobalNodeTransform(model, localNodeTransforms, root, glm::mat4(1.0f), globalNodeTransforms);
			}
			nodeGlobalTransforms = globalNodeTransforms;

			for (size_t k=0; k < skin.joints.size(); k++) {
				int nodeIndex = skin.joints[k];
				skinObject.globalJointTransforms[k] = globalNodeTransforms[nodeIndex];
				skinObject.jointMatrices[k] = skinObject.globalJointTransforms[k]*skinObject.inverseBindMatrices[k];
			}

			// ----------------------------------------------

			skinObjects.push_back(skinObject);
		}
		return skinObjects;
	}

	int findKeyframeIndex(const std::vector<float>& times, float animationTime)
	{
		int left = 0;
		int right = times.size() - 1;

		while (left <= right) {
			int mid = (left + right) / 2;

			if (mid + 1 < times.size() && times[mid] <= animationTime && animationTime < times[mid + 1]) {
				return mid;
			}
			else if (times[mid] > animationTime) {
				right = mid - 1;
			}
			else { // animationTime >= times[mid + 1]
				left = mid + 1;
			}
		}

		// Target not found
		return times.size() - 2;
	}

	std::vector<AnimationObject> prepareAnimation(const tinygltf::Model &model)
	{
		std::vector<AnimationObject> animationObjects;
		for (const auto &anim : model.animations) {
			AnimationObject animationObject;

			for (const auto &sampler : anim.samplers) {
				SamplerObject samplerObject;

				const tinygltf::Accessor &inputAccessor = model.accessors[sampler.input];
				const tinygltf::BufferView &inputBufferView = model.bufferViews[inputAccessor.bufferView];
				const tinygltf::Buffer &inputBuffer = model.buffers[inputBufferView.buffer];

				assert(inputAccessor.componentType == TINYGLTF_COMPONENT_TYPE_FLOAT);
				assert(inputAccessor.type == TINYGLTF_TYPE_SCALAR);

				// Input (time) values
				samplerObject.input.resize(inputAccessor.count);

				const unsigned char *inputPtr = &inputBuffer.data[inputBufferView.byteOffset + inputAccessor.byteOffset];
				const float *inputBuf = reinterpret_cast<const float*>(inputPtr);

				// Read input (time) values
				int stride = inputAccessor.ByteStride(inputBufferView);
				for (size_t i = 0; i < inputAccessor.count; ++i) {
					samplerObject.input[i] = *reinterpret_cast<const float*>(inputPtr + i * stride);
				}

				const tinygltf::Accessor &outputAccessor = model.accessors[sampler.output];
				const tinygltf::BufferView &outputBufferView = model.bufferViews[outputAccessor.bufferView];
				const tinygltf::Buffer &outputBuffer = model.buffers[outputBufferView.buffer];

				assert(outputAccessor.componentType == TINYGLTF_COMPONENT_TYPE_FLOAT);

				const unsigned char *outputPtr = &outputBuffer.data[outputBufferView.byteOffset + outputAccessor.byteOffset];
				const float *outputBuf = reinterpret_cast<const float*>(outputPtr);

				int outputStride = outputAccessor.ByteStride(outputBufferView);

				// Output values
				samplerObject.output.resize(outputAccessor.count);

				for (size_t i = 0; i < outputAccessor.count; ++i) {

					if (outputAccessor.type == TINYGLTF_TYPE_VEC3) {
						memcpy(&samplerObject.output[i], outputPtr + i * 3 * sizeof(float), 3 * sizeof(float));
					} else if (outputAccessor.type == TINYGLTF_TYPE_VEC4) {
						memcpy(&samplerObject.output[i], outputPtr + i * 4 * sizeof(float), 4 * sizeof(float));
					} else {
						std::cout << "Unsupport accessor type ..." << std::endl;
					}

				}

				animationObject.samplers.push_back(samplerObject);
			}

			animationObjects.push_back(animationObject);
		}
		return animationObjects;
	}

	void updateAnimation(
		const tinygltf::Model &model,
		const tinygltf::Animation &anim,
		const AnimationObject &animationObject,
		float time,
		std::vector<glm::mat4> &nodeTransforms)
	{
		// There are many channels so we have to accumulate the transforms
		for (const auto &channel : anim.channels) {

			int targetNodeIndex = channel.target_node;
			const auto &sampler = anim.samplers[channel.sampler];

			// Access output (value) data for the channel
			const tinygltf::Accessor &outputAccessor = model.accessors[sampler.output];
			const tinygltf::BufferView &outputBufferView = model.bufferViews[outputAccessor.bufferView];
			const tinygltf::Buffer &outputBuffer = model.buffers[outputBufferView.buffer];

			// Calculate current animation time (wrap if necessary)
			const std::vector<float> &times = animationObject.samplers[channel.sampler].input;
			float animationTime = (times.size() > 1) ? fmod(time, times.back()) : 0.0f;

			// ----------------------------------------------------------
			// TODO: Find a keyframe for getting animation data
			// ----------------------------------------------------------

			int keyframeIndex = (times.size() > 1) ? findKeyframeIndex(times,animationTime) : 0;

			const unsigned char *outputPtr = &outputBuffer.data[outputBufferView.byteOffset + outputAccessor.byteOffset];
			const float *outputBuf = reinterpret_cast<const float*>(outputPtr);

			// -----------------------------------------------------------
			// TODO: Add interpolation for smooth animation
			// -----------------------------------------------------------
			int nextKeyframe = (times.size() > 1) ? keyframeIndex + 1 : 0;

			float t0 = times[keyframeIndex];
			float t1 = times[nextKeyframe];
			float t = (t1 > t0) ? (animationTime - t0) / (t1 - t0) : 0.0f;

			if (channel.target_path == "translation") {
				glm::vec3 translation0, translation1;
				memcpy(&translation0, outputPtr + keyframeIndex * 3 * sizeof(float), 3 * sizeof(float));
				memcpy(&translation1, outputPtr + nextKeyframe * 3 * sizeof(float), 3 * sizeof(float));

				glm::vec3 translation = glm::mix(translation0, translation1, t);
				nodeTransforms[targetNodeIndex] = glm::translate(nodeTransforms[targetNodeIndex], translation);
			} else if (channel.target_path == "rotation") {
				glm::quat rotation0, rotation1;
				memcpy(&rotation0, outputPtr + keyframeIndex * 4 * sizeof(float), 4 * sizeof(float));
				memcpy(&rotation1, outputPtr + nextKeyframe * 4 * sizeof(float), 4 * sizeof(float));

				glm::quat rotation = glm::slerp(rotation0, rotation1, t);
				nodeTransforms[targetNodeIndex] *= glm::mat4_cast(rotation);
			} else if (channel.target_path == "scale") {
				glm::vec3 scale0, scale1;
				memcpy(&scale0, outputPtr + keyframeIndex * 3 * sizeof(float), 3 * sizeof(float));
				memcpy(&scale1, outputPtr + nextKeyframe * 3 * sizeof(float), 3 * sizeof(float));

				glm::vec3 scale = glm::mix(scale0, scale1, t);
				nodeTransforms[targetNodeIndex] = glm::scale(nodeTransforms[targetNodeIndex], scale);
			}
		}
	}

	void updateSkinning(const std::vector<glm::mat4> &nodeTransforms) {

		// -------------------------------------------------
		// TODO: Recompute joint matrices
		// -------------------------------------------------

		// recompute global node transforms
		SkinObject &skinObject = skinObjects[0];
		const tinygltf::Skin &skin = model.skins[0];
		const tinygltf::Scene &scene = model.scenes[model.defaultScene];

		std::vector<glm::mat4> globalNodeTransforms(model.nodes.size(), glm::mat4(1.0f));
		for (int root : scene.nodes) {
			computeGlobalNodeTransform(model, nodeTransforms, root, glm::mat4(1.0f), globalNodeTransforms);
		}
		nodeGlobalTransforms = globalNodeTransforms;

		for (size_t k=0; k < skin.joints.size(); k++) {
			int nodeIndex = skin.joints[k];
			skinObject.globalJointTransforms[k] = globalNodeTransforms[nodeIndex];
			skinObject.jointMatrices[k] = skinObject.globalJointTransforms[k]*skinObject.inverseBindMatrices[k];
		}
	}

	// Animations that do not exist are wrapped into range, so a wrong clip number cannot crash
	int clampClip(int clip) const {
		return model.animations.empty() ? 0 : clip % (int)model.animations.size();
	}

	// How long one loop of a clip lasts: its last keyframe time
	float clipDuration(int clip) const {
		if (animationObjects.empty()) return 1.0f;
		float d = 0.0f;
		for (const SamplerObject &sampler : animationObjects[clampClip(clip)].samplers) {
			if (!sampler.input.empty()) d = std::max(d, sampler.input.back());
		}
		return d > 0.0f ? d : 1.0f;
	}

	// Pose the skeleton at 'time' seconds into animation 'clip'
	void update(int clip, float time) {

		if (!loaded || model.animations.size() == 0) return;

		int index = clampClip(clip);
		if (index != lastAnimationShown) {
			std::cout << "Playing animation " << index << ": " << model.animations[index].name << std::endl;
			lastAnimationShown = index;
		}

		const tinygltf::Animation &animation = model.animations[index];
		const AnimationObject &animationObject = animationObjects[index];

		// Nodes the animation drives start from identity (the channels are accumulated onto it).
		// Nodes it does not drive keep their rest pose.
		std::vector<bool> animated(model.nodes.size(), false);
		for (const auto &channel : animation.channels) {
			animated[channel.target_node] = true;
		}

		std::vector<glm::mat4> nodeTransforms(model.nodes.size(), glm::mat4(1.0f));
		for (size_t i = 0; i < nodeTransforms.size(); ++i) {
			nodeTransforms[i] = animated[i] ? glm::mat4(1.0f) : getNodeTransform(model.nodes[i]);
		}

		updateAnimation(model, animation, animationObject, time, nodeTransforms);
		updateSkinning(nodeTransforms);
	}

	// The stag in its current pose (the last update() call) as triangles for the ray tracer, in its own space: the
	// same linear blend skinning that the vertex shader does, done on the CPU. The caller places it with the stag's
	// matrix. Skinned meshes follow the joint matrices; the others (the horns) their node's transform.
	std::shared_ptr<RTMesh> buildPosedRTMesh() const
	{
		auto mesh = std::make_shared<RTMesh>();
		if (!loaded || skinObjects.empty()) return mesh;
		const std::vector<glm::mat4> &joints = skinObjects[0].jointMatrices;

		std::function<void(int)> visit = [&](int nodeIndex) {
			const tinygltf::Node &node = model.nodes[nodeIndex];
			if (node.mesh >= 0 && node.mesh < (int)model.meshes.size()) {
				for (const tinygltf::Primitive &prim : model.meshes[node.mesh].primitives) {
					auto pit = prim.attributes.find("POSITION");
					if (prim.indices < 0 || pit == prim.attributes.end()) continue;
					if (prim.mode != TINYGLTF_MODE_TRIANGLES && prim.mode != -1) continue;
					const tinygltf::Accessor &pa = model.accessors[pit->second];
					if (pa.componentType != TINYGLTF_COMPONENT_TYPE_FLOAT || pa.type != TINYGLTF_TYPE_VEC3) continue;
					const tinygltf::BufferView &pv = model.bufferViews[pa.bufferView];
					const unsigned char *pdata = model.buffers[pv.buffer].data.data() + pv.byteOffset + pa.byteOffset;
					size_t pstride = pa.ByteStride(pv);

					// Joints and weights (only for skinned nodes)
					const unsigned char *jdata = nullptr, *wdata = nullptr;
					size_t jstride = 0, wstride = 0;
					int jtype = 0, wtype = 0;
					if (node.skin >= 0) {
						auto jit = prim.attributes.find("JOINTS_0"), wit = prim.attributes.find("WEIGHTS_0");
						if (jit == prim.attributes.end() || wit == prim.attributes.end()) continue;
						const tinygltf::Accessor &ja = model.accessors[jit->second], &wa = model.accessors[wit->second];
						const tinygltf::BufferView &jv = model.bufferViews[ja.bufferView], &wv = model.bufferViews[wa.bufferView];
						jdata = model.buffers[jv.buffer].data.data() + jv.byteOffset + ja.byteOffset;
						wdata = model.buffers[wv.buffer].data.data() + wv.byteOffset + wa.byteOffset;
						jstride = ja.ByteStride(jv); wstride = wa.ByteStride(wv);
						jtype = ja.componentType; wtype = wa.componentType;
					}

					// Every vertex of the primitive, moved to where the skeleton puts it
					std::vector<glm::vec3> posed(pa.count);
					for (size_t i = 0; i < pa.count; ++i) {
						const float *f = reinterpret_cast<const float *>(pdata + i * pstride);
						glm::vec4 p(f[0], f[1], f[2], 1.0f);
						if (node.skin >= 0) {
							int j[4]; float w[4];
							for (int k = 0; k < 4; ++k) {
								if (jtype == TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE) j[k] = jdata[i * jstride + k];
								else j[k] = reinterpret_cast<const unsigned short *>(jdata + i * jstride)[k];
								if (wtype == TINYGLTF_COMPONENT_TYPE_FLOAT) w[k] = reinterpret_cast<const float *>(wdata + i * wstride)[k];
								else if (wtype == TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE) w[k] = wdata[i * wstride + k] / 255.0f;
								else w[k] = reinterpret_cast<const unsigned short *>(wdata + i * wstride)[k] / 65535.0f;
							}
							glm::mat4 skin(0.0f);
							for (int k = 0; k < 4; ++k)
								if (w[k] > 0.0f && j[k] < (int)joints.size()) skin += w[k] * joints[j[k]];
							posed[i] = glm::vec3(skin * p);
						} else {
							posed[i] = glm::vec3(nodeGlobalTransforms[nodeIndex] * p);
						}
					}

					const tinygltf::Accessor &ia = model.accessors[prim.indices];
					const tinygltf::BufferView &iv = model.bufferViews[ia.bufferView];
					const unsigned char *idata = model.buffers[iv.buffer].data.data() + iv.byteOffset + ia.byteOffset;
					size_t istride = ia.ByteStride(iv);
					auto index = [&](size_t i) -> size_t {
						const unsigned char *q = idata + i * istride;
						if (ia.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE) return *q;
						if (ia.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT) return *reinterpret_cast<const unsigned short *>(q);
						return *reinterpret_cast<const unsigned int *>(q);
					};
					for (size_t i = 0; i + 2 < ia.count; i += 3) {
						size_t a = index(i), b = index(i + 1), c = index(i + 2);
						if (a >= posed.size() || b >= posed.size() || c >= posed.size()) continue;
						if (glm::length(glm::cross(posed[b] - posed[a], posed[c] - posed[a])) < 1e-9f) continue;
						mesh->prims.push_back(RTPrim::triangle(posed[a], posed[b], posed[c], glm::vec3(0.5f)));
					}
				}
			}
			for (int child : node.children) visit(child);
		};
		const tinygltf::Scene &scene = model.scenes[model.defaultScene];
		for (int root : scene.nodes) visit(root);
		mesh->finish();
		return mesh;
	}

	int lastAnimationShown = -1;

	bool loadModel(tinygltf::Model &model, const char *filename) {
		tinygltf::TinyGLTF loader;
		std::string err;
		std::string warn;

		bool res = loader.LoadASCIIFromFile(&model, &err, &warn, filename);
		if (!warn.empty()) {
			std::cout << "WARN: " << warn << std::endl;
		}

		if (!err.empty()) {
			std::cout << "ERR: " << err << std::endl;
		}

		if (!res)
			std::cout << "Failed to load glTF: " << filename << std::endl;
		else
			std::cout << "Loaded glTF: " << filename << std::endl;

		return res;
	}

	void initialize(const char *filename) {
		// Modify your path if needed
		if (!loadModel(model, filename)) {
			return;
		}

		// Fallback texture for primitives that have none
		whiteTexture = createWhiteTexture();

		// Prepare buffers for rendering
		primitiveObjects = bindModel(model);

		// Prepare joint matrices
		skinObjects = prepareSkinning(model);
		if (skinObjects.empty()) {
			std::cerr << "This model has no skin, so it cannot be skinned." << std::endl;
			return;
		}
		if (skinObjects[0].jointMatrices.size() > kMaxJoints) {
			std::cerr << "Model has " << skinObjects[0].jointMatrices.size()
					  << " joints, the shader only supports " << kMaxJoints << "." << std::endl;
		}

		// Prepare animation data
		animationObjects = prepareAnimation(model);
		for (size_t i = 0; i < model.animations.size(); ++i) {
			std::cout << "Animation " << i << ": " << model.animations[i].name << std::endl;
		}

		// Create and compile our GLSL programs from the shaders
		programID = LoadShadersFromFile("../final_project/shader/bot.vert", "../final_project/shader/bot.frag");
		depthProgramID = LoadShadersFromFile("../final_project/shader/bot_depth.vert", "../final_project/shader/depth.frag");
		gProgramID = LoadShadersFromFile("../final_project/shader/bot.vert", "../final_project/shader/gbuffer.frag");
		g = lookupGeoIDs(gProgramID);
		if (programID == 0 || depthProgramID == 0)
		{
			std::cerr << "Failed to load shaders." << std::endl;
			return;
		}

		// Get a handle for GLSL variables
		mvpMatrixID = glGetUniformLocation(programID, "MVP");
		modelMatrixID = glGetUniformLocation(programID, "modelMatrix");
		normalMatrixID = glGetUniformLocation(programID, "normalMatrix");
		lightSpaceMatrixID = glGetUniformLocation(programID, "lightSpaceMVP");
		jointMatricesID = glGetUniformLocation(programID, "jointMatrices");
		nodeMatrixID = glGetUniformLocation(programID, "nodeMatrix");
		skinnedID = glGetUniformLocation(programID, "skinned");
		shadowMapID = glGetUniformLocation(programID, "shadowMap");
		lightDirectionID = glGetUniformLocation(programID, "lightDirection");
		lightIntensityID = glGetUniformLocation(programID, "lightIntensity");
		objectColorID = glGetUniformLocation(programID, "objectColor");
		textureSamplerID = glGetUniformLocation(programID, "textureSampler");
		baseColorFactorID = glGetUniformLocation(programID, "baseColorFactor");
		alphaCutoffID = glGetUniformLocation(programID, "alphaCutoff");

		depthMatrixID = glGetUniformLocation(depthProgramID, "MVP");
		depthJointMatricesID = glGetUniformLocation(depthProgramID, "jointMatrices");
		depthNodeMatrixID = glGetUniformLocation(depthProgramID, "nodeMatrix");
		depthSkinnedID = glGetUniformLocation(depthProgramID, "skinned");

		loaded = true;
	}

	void bindMesh(std::vector<PrimitiveObject> &primitiveObjects,
				tinygltf::Model &model, tinygltf::Mesh &mesh) {

		std::map<int, GLuint> vbos;
		for (size_t i = 0; i < model.bufferViews.size(); ++i) {
			const tinygltf::BufferView &bufferView = model.bufferViews[i];

			int target = bufferView.target;

			if (bufferView.target == 0) {
				// The bufferView with target == 0 in our model refers to
				// the skinning weights, for 25 joints, each 4x4 matrix (16 floats), totaling to 400 floats or 1600 bytes.
				// So it is considered safe to skip the warning.
				//std::cout << "WARN: bufferView.target is zero" << std::endl;
				continue;
			}

			const tinygltf::Buffer &buffer = model.buffers[bufferView.buffer];
			GLuint vbo;
			glGenBuffers(1, &vbo);
			glBindBuffer(target, vbo);
			glBufferData(target, bufferView.byteLength,
						&buffer.data.at(0) + bufferView.byteOffset, GL_STATIC_DRAW);

			vbos[i] = vbo;
		}

		// Each mesh can contain several primitives (or parts), each we need to
		// bind to an OpenGL vertex array object
		for (size_t i = 0; i < mesh.primitives.size(); ++i) {

			tinygltf::Primitive primitive = mesh.primitives[i];
			tinygltf::Accessor indexAccessor = model.accessors[primitive.indices];

			GLuint vao;
			glGenVertexArrays(1, &vao);
			glBindVertexArray(vao);

			for (auto &attrib : primitive.attributes) {
				tinygltf::Accessor accessor = model.accessors[attrib.second];
				int byteStride =
					accessor.ByteStride(model.bufferViews[accessor.bufferView]);
				glBindBuffer(GL_ARRAY_BUFFER, vbos[accessor.bufferView]);

				int size = 1;
				if (accessor.type != TINYGLTF_TYPE_SCALAR) {
					size = accessor.type;
				}

				int vaa = -1;
				if (attrib.first.compare("POSITION") == 0) vaa = 0;
				if (attrib.first.compare("NORMAL") == 0) vaa = 1;
				if (attrib.first.compare("TEXCOORD_0") == 0) vaa = 2;
				if (attrib.first.compare("JOINTS_0") == 0) vaa = 3;
				if (attrib.first.compare("WEIGHTS_0") == 0) vaa = 4;
				if (vaa > -1) {
					glEnableVertexAttribArray(vaa);
					glVertexAttribPointer(vaa, size, accessor.componentType,
										accessor.normalized ? GL_TRUE : GL_FALSE,
										byteStride, BUFFER_OFFSET(accessor.byteOffset));
				} else {
					std::cout << "vaa missing: " << attrib.first << std::endl;
				}
			}

			// Record VAO for later use
			PrimitiveObject primitiveObject;
			primitiveObject.vao = vao;
			primitiveObject.vbos = vbos;

			// Material of this primitive
			MaterialParams mp = getPrimitiveMaterial(model, primitive, textureCache, whiteTexture);
			primitiveObject.texture = mp.texture;
			primitiveObject.baseColor = mp.baseColor;
			primitiveObject.alphaCutoff = mp.alphaCutoff;
			primitiveObject.doubleSided = mp.doubleSided;
			primitiveObjects.push_back(primitiveObject);

			glBindVertexArray(0);
		}
	}

	void bindModelNodes(std::vector<PrimitiveObject> &primitiveObjects,
						tinygltf::Model &model,
						tinygltf::Node &node) {
		// Bind buffers for the current mesh at the node
		if ((node.mesh >= 0) && (node.mesh < model.meshes.size())) {
			meshFirstPrimitive[node.mesh] = primitiveObjects.size();
			bindMesh(primitiveObjects, model, model.meshes[node.mesh]);
		}

		// Recursive into children nodes
		for (size_t i = 0; i < node.children.size(); i++) {
			assert((node.children[i] >= 0) && (node.children[i] < model.nodes.size()));
			bindModelNodes(primitiveObjects, model, model.nodes[node.children[i]]);
		}
	}

	std::vector<PrimitiveObject> bindModel(tinygltf::Model &model) {
		std::vector<PrimitiveObject> primitiveObjects;

		const tinygltf::Scene &scene = model.scenes[model.defaultScene];
		for (size_t i = 0; i < scene.nodes.size(); ++i) {
			assert((scene.nodes[i] >= 0) && (scene.nodes[i] < model.nodes.size()));
			bindModelNodes(primitiveObjects, model, model.nodes[scene.nodes[i]]);
		}

		return primitiveObjects;
	}

	void drawMesh(const std::vector<PrimitiveObject> &primitiveObjects,
				tinygltf::Model &model, tinygltf::Mesh &mesh, size_t firstPrimitive) {

		for (size_t i = 0; i < mesh.primitives.size(); ++i)
		{
			GLuint vao = primitiveObjects[firstPrimitive + i].vao;
			std::map<int, GLuint> vbos = primitiveObjects[firstPrimitive + i].vbos;

			glBindVertexArray(vao);

			tinygltf::Primitive primitive = mesh.primitives[i];
			tinygltf::Accessor indexAccessor = model.accessors[primitive.indices];

			glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, vbos.at(indexAccessor.bufferView));

			const PrimitiveObject &obj = primitiveObjects[firstPrimitive + i];
			if (mainPass) {
				glActiveTexture(GL_TEXTURE1);
				glBindTexture(GL_TEXTURE_2D, obj.texture);
				glUniform4fv(baseColorFactorID, 1, glm::value_ptr(obj.baseColor));
				glUniform1f(alphaCutoffID, obj.alphaCutoff);
				glActiveTexture(GL_TEXTURE0);
			}
			else if (geomPass) {
				glActiveTexture(GL_TEXTURE1);
				glBindTexture(GL_TEXTURE_2D, obj.texture);
				glUniform4fv(g.baseColor, 1, glm::value_ptr(obj.baseColor));
				glUniform1f(g.alpha, obj.alphaCutoff);
				glActiveTexture(GL_TEXTURE0);
			}

			GLboolean cullWasOn = glIsEnabled(GL_CULL_FACE);
			if (obj.doubleSided) glDisable(GL_CULL_FACE);

			glDrawElements(primitive.mode, indexAccessor.count,
						indexAccessor.componentType,
						BUFFER_OFFSET(indexAccessor.byteOffset));

			if (obj.doubleSided && cullWasOn) glEnable(GL_CULL_FACE);

			glBindVertexArray(0);
		}
	}

	void drawModelNodes(const std::vector<PrimitiveObject>& primitiveObjects,
						tinygltf::Model &model, int nodeIndex) {
		tinygltf::Node &node = model.nodes[nodeIndex];

		// Draw the mesh at the node, and recursively do so for children nodes
		if ((node.mesh >= 0) && (node.mesh < model.meshes.size())) {
			// Skinned meshes are placed by the joint matrices; other meshes (the horns) by their node transform
			bool isSkinned = node.skin >= 0;
			glm::mat4 nodeMatrix = isSkinned ? glm::mat4(1.0f) : nodeGlobalTransforms[nodeIndex];
			glUniform1i(activeSkinnedID, isSkinned ? 1 : 0);
			glUniformMatrix4fv(activeNodeMatrixID, 1, GL_FALSE, glm::value_ptr(nodeMatrix));

			drawMesh(primitiveObjects, model, model.meshes[node.mesh], meshFirstPrimitive.at(node.mesh));
		}
		for (size_t i = 0; i < node.children.size(); i++) {
			drawModelNodes(primitiveObjects, model, node.children[i]);
		}
	}
	void drawModel(const std::vector<PrimitiveObject>& primitiveObjects,
				tinygltf::Model &model) {
		// Draw all nodes
		const tinygltf::Scene &scene = model.scenes[model.defaultScene];
		for (size_t i = 0; i < scene.nodes.size(); ++i) {
			drawModelNodes(primitiveObjects, model, scene.nodes[i]);
		}
	}

	// pass 1 = depth from the light (shadow map), pass 2 = lit scene from the camera, pass 3 = SSAO G-buffer
	void render(glm::mat4 vp, glm::mat4 lightVP, glm::mat4 modelMatrix, int pass, GLuint shadowTexture, glm::vec3 lightDir) {
		if (!loaded) return;

		// Joint matrices for linear blend skinning (as in lab 4)
		const SkinObject &skinObject = skinObjects[0];
		GLsizei jointCount = (GLsizei)std::min<size_t>(skinObject.jointMatrices.size(), kMaxJoints);

		geomPass = (pass == 3);

		if (pass == 3) {
			glUseProgram(gProgramID);

			glm::mat4 mvp = vp * modelMatrix;
			glm::mat3 normalMatrix = glm::transpose(glm::inverse(glm::mat3(modelMatrix)));
			glUniformMatrix4fv(g.mvp, 1, GL_FALSE, &mvp[0][0]);
			glUniformMatrix4fv(g.model, 1, GL_FALSE, &modelMatrix[0][0]);
			glUniformMatrix3fv(g.normal, 1, GL_FALSE, &normalMatrix[0][0]);
			glUniformMatrix4fv(g.view, 1, GL_FALSE, &currentView[0][0]);
			glUniformMatrix4fv(g.joints, jointCount, GL_FALSE, glm::value_ptr(skinObject.jointMatrices[0]));
			glUniform1i(g.texture, 1);

			mainPass = false;
			activeSkinnedID = g.skinned;
			activeNodeMatrixID = g.node;
		} else if (pass == 1) {
			glUseProgram(depthProgramID);

			glm::mat4 lightMVP = lightVP * modelMatrix;
			glUniformMatrix4fv(depthMatrixID, 1, GL_FALSE, &lightMVP[0][0]);
			glUniformMatrix4fv(depthJointMatricesID, jointCount, GL_FALSE, glm::value_ptr(skinObject.jointMatrices[0]));

			mainPass = false;
			activeSkinnedID = depthSkinnedID;
			activeNodeMatrixID = depthNodeMatrixID;
		} else {
			glUseProgram(programID);
			setFog(programID);
			setLanterns(programID);
			setAO(programID);

			glm::mat4 mvp = vp * modelMatrix;
			glm::mat4 lightMVP = lightVP * modelMatrix;
			glm::mat3 normalMatrix = glm::transpose(glm::inverse(glm::mat3(modelMatrix)));

			glUniformMatrix4fv(mvpMatrixID, 1, GL_FALSE, &mvp[0][0]);
			glUniformMatrix4fv(modelMatrixID, 1, GL_FALSE, &modelMatrix[0][0]);
			glUniformMatrix3fv(normalMatrixID, 1, GL_FALSE, &normalMatrix[0][0]);
			glUniformMatrix4fv(lightSpaceMatrixID, 1, GL_FALSE, &lightMVP[0][0]);
			glUniformMatrix4fv(jointMatricesID, jointCount, GL_FALSE, glm::value_ptr(skinObject.jointMatrices[0]));

			// Set light data
			glUniform3fv(lightDirectionID, 1, &lightDir[0]);
			glUniform3fv(lightIntensityID, 1, &lightIntensity[0]);
			glUniform3f(objectColorID, 1.0f, 1.0f, 1.0f);

			glActiveTexture(GL_TEXTURE0);
			glBindTexture(GL_TEXTURE_2D, shadowTexture);
			glUniform1i(shadowMapID, 0);

			// Model texture: texture unit 1 (shadow map is on unit 0)
			glUniform1i(textureSamplerID, 1);
			mainPass = true;

			activeSkinnedID = skinnedID;
			activeNodeMatrixID = nodeMatrixID;
		}

		// Draw the GLTF model
		drawModel(primitiveObjects, model);
	}

	void cleanup() {
		if (!loaded) return;
		std::set<GLuint> buffers;
		for (const PrimitiveObject& obj : primitiveObjects) {
			glDeleteVertexArrays(1, &obj.vao);
			for (const auto& vbo : obj.vbos) {
				buffers.insert(vbo.second);
			}
		}
		for (GLuint buffer : buffers) {
			glDeleteBuffers(1, &buffer);
		}
		for (auto &kv : textureCache) glDeleteTextures(1, &kv.second);
		if (whiteTexture) glDeleteTextures(1, &whiteTexture);
		glDeleteProgram(programID);
		glDeleteProgram(depthProgramID);
		glDeleteProgram(gProgramID);
	}
};

// ---------------------------------------------------------------------------
// What the stag does: eat for a while, walk a few steps, eat again. A small state machine.
// Each state plays its own clip from the start (clipTime restarts at 0), and lasts a whole number of loops of
// that clip, so a state always ends where its clip loops and the next one starts from its first frame.
// The walk clip plays in place, so the stag is moved here, along the direction it faces.
// ---------------------------------------------------------------------------
static const int   kStagEatClip = 3;				// animation numbers in stag.gltf (printed when the program starts)
static const int   kStagWalkClip = 12;
static const float kStagEatMinSeconds = 5.0f;		// it eats at least this long, rounded up to whole loops of the clip
static const int   kStagEatExtraLoops = 2;			// plus 0 to this many more loops
static const int   kStagWalkLoopsMin = 2;			// it walks for this many walk cycles ("a few steps")
static const int   kStagWalkLoopsMax = 4;
static const float kStagWalkSpeed = 45.0f;			// world units per second. Tune until the hooves do not slide on the ground
static const float kStagTurnRate = 1.2f;			// radians per second
static const float kStagWanderRadius = 130.0f;		// beyond this distance from the clearing's centre it turns back
static const float kStagForwardYaw = 0.0f;			// added to the heading if the model walks sideways or backwards (try 1.5708 or 3.1416)
static const float kStagScale = 35.0f;				// the stag is about 4.2 units tall in the file, so this makes it about 150

struct StagBehaviour {
	enum State { EATING, WALKING };
	State state = EATING;
	float clipTime = 0.0f;			// seconds into the current clip
	float stateDuration = 0.0f;		// seconds the current state lasts
	glm::vec2 position = glm::vec2(0.0f);
	glm::vec2 home = glm::vec2(0.0f);			// the middle of its clearing: it wanders around this point
	float yaw = glm::radians(60.0f);			// the direction it faces now
	float targetYaw = glm::radians(60.0f);		// the direction it is turning towards
	std::mt19937 rng{ 2026u };					// seeded from its cell: the same stag does the same thing every run

	void init(const StagSpawn &spawn) {
		position = home = spawn.position;
		yaw = targetYaw = spawn.yaw;
		std::seed_seq seq{ (uint32_t)spawn.cx, (uint32_t)spawn.cz, worldSeed, 7919u };
		rng.seed(seq);
	}

	int clip() const { return state == EATING ? kStagEatClip : kStagWalkClip; }

	void begin(State s, const MyBot &bot) {
		state = s;
		clipTime = 0.0f;
		if (state == EATING) {
			float loop = bot.clipDuration(kStagEatClip);
			int loops = (int)std::ceil(kStagEatMinSeconds / loop) + (int)(rand01(rng) * (kStagEatExtraLoops + 1));
			stateDuration = loops * loop;
		} else {
			float loop = bot.clipDuration(kStagWalkClip);
			int loops = kStagWalkLoopsMin + (int)(rand01(rng) * (kStagWalkLoopsMax - kStagWalkLoopsMin + 1));
			stateDuration = loops * loop;
			targetYaw = yaw + randRange(rng, -1.0f, 1.0f);		// a new heading, up to about 60 degrees either side
		}
	}

	void update(float dt, const MyBot &bot) {
		if (stateDuration <= 0.0f) {						// first frame: it starts by eating, part way through a loop
			begin(EATING, bot);							// so that the stags of different cells are not in step
			clipTime = rand01(rng) * 0.5f * stateDuration;
		}
		clipTime += dt;

		if (state == WALKING) {
			// Too far from the clearing's centre: head back (the clearing has no trees or water in it)
			glm::vec2 toCentre = home - position;
			if (glm::length(toCentre) > kStagWanderRadius) targetYaw = atan2(toCentre.x, toCentre.y);

			// Turn towards the target by the shortest way round, at a limited speed
			float diff = atan2(sin(targetYaw - yaw), cos(targetYaw - yaw));
			float step = kStagTurnRate * dt;
			yaw += glm::clamp(diff, -step, step);

			float heading = yaw + kStagForwardYaw;
			position += kStagWalkSpeed * dt * glm::vec2(sin(heading), cos(heading));
		}

		if (clipTime >= stateDuration) begin(state == EATING ? WALKING : EATING, bot);
	}

	glm::mat4 matrix() const {
		glm::mat4 m = glm::translate(glm::mat4(1.0f), glm::vec3(position.x, 0.0f, position.y));
		m = glm::rotate(m, yaw, glm::vec3(0.0f, 1.0f, 0.0f));
		return glm::scale(m, glm::vec3(kStagScale));
	}
};

// ===========================================================================
// The ray tracer itself is in raytracer.h / raytracer.cpp. This part describes the scene to it: stand-in shapes for
// the trees, rocks, lanterns and stags (the shapes are what keeps it fast: there is no triangle mesh in it).
// ===========================================================================
static const glm::vec3 kRTPineColour(0.035f, 0.075f, 0.05f);					// albedo: about the colour of the pine models
static const glm::vec3 kRTRockColour(0.22f, 0.22f, 0.24f);
static const glm::vec3 kRTLanternColour(0.10f, 0.08f, 0.06f);
static const glm::vec3 kRTStagColour(0.30f, 0.20f, 0.12f);
static const float kRTStagMeshRange = 1400.0f;			// stags closer than this get their real triangles in the ray tracer
static const int kRTStagMeshMax = 6;					// at most this many (the posing and the BVH take a few milliseconds each)

// ---------------------------------------------------------------------------
// Building the scene from the generated cells
// ---------------------------------------------------------------------------
static std::shared_ptr<const RTScene> buildRTScene(const std::vector<PropInstance> &props, const Model *models)
{
	auto t0 = std::chrono::steady_clock::now();
	auto scene = std::make_shared<RTScene>();
	for (const PropInstance &p : props) {
		if (p.type != ASSET_PINE && p.type != ASSET_ROCK && p.type != ASSET_LANTERN) continue;
		const Model &model = models[p.slot];
		glm::mat4 m = glm::scale(placementMatrix(p), glm::vec3(model.baseScale));		// the model's own space to the world

		if (p.type == ASSET_LANTERN) {
			// The glass: a small sphere that glows, so the lantern shows up in the water
			glm::vec3 pos = glm::vec3(m * glm::vec4(model.lightLocal, 1.0f));
			RTPrim glass = RTPrim::ellipsoid(pos, glm::vec3(13.0f), 0.0f, glm::vec3(0.0f));
			glass.refl = EMIT;
			glass.emission = lanternColour * lanternGlow;
			scene->prims.push_back(glass);
			if (model.rtMesh) scene->prims.push_back(RTPrim::instance(model.rtMesh.get(), m, kRTLanternColour, 0.0f));		// the pole and the arm
			continue;
		}

		if (model.rtMesh && !model.rtMesh->prims.empty()) {
			// The real triangles: an instance of the model's mesh. Wet rocks are a weak mirror, so reflected rays can recurse.
			bool pine = (p.type == ASSET_PINE);
			scene->prims.push_back(RTPrim::instance(model.rtMesh.get(), m, pine ? kRTPineColour : kRTRockColour, pine ? 0.0f : 0.25f));
			continue;
		}

		// No triangles (the mesh could not be read): the old stand-in shapes, from the model's box
		float s = sin(p.yaw), c = cos(p.yaw);
		glm::vec3 lo = modelBoundsMin[p.slot] * p.scale, hi = modelBoundsMax[p.slot] * p.scale;
		glm::vec3 centreLocal = 0.5f * (lo + hi);
		glm::vec3 half = 0.5f * (hi - lo);
		glm::vec3 centre = p.position + rtRotY(centreLocal, s, c);
		if (p.type == ASSET_PINE) {
			float H = hi.y - lo.y;
			float baseY = p.position.y + lo.y;
			float R = std::max(half.x, half.z) * 0.8f;
			scene->prims.push_back(RTPrim::cone(glm::vec3(centre.x, baseY + 0.12f * H, centre.z), 0.88f * H, R, kRTPineColour));
			scene->prims.push_back(RTPrim::cone(glm::vec3(centre.x, baseY, centre.z), 0.6f * H, 0.05f * R, kRTPineColour));
		} else {
			RTPrim rock = RTPrim::ellipsoid(glm::vec3(centre.x, p.position.y + centreLocal.y, centre.z), half, p.yaw, kRTRockColour);
			rock.reflectivity = 0.25f;
			scene->prims.push_back(rock);
		}
	}
	scene->finish();
	std::cout << "Ray tracer scene: " << scene->prims.size() << " instances and shapes, built in "
			  << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() << " ms" << std::endl;
	return scene;
}

// The stag is a body and a head with a neck, in its own units (it is scaled by kStagScale and turned by its yaw)
static void addStagPrims(const StagBehaviour &b, std::vector<RTPrim> &out) {
	glm::vec3 base(b.position.x, 0.0f, b.position.y);
	float s = sin(b.yaw), c = cos(b.yaw);
	out.push_back(RTPrim::ellipsoid(base + rtRotY(glm::vec3(0.0f, 62.0f, 0.0f), s, c), glm::vec3(24.0f, 32.0f, 50.0f), b.yaw, kRTStagColour));
	out.push_back(RTPrim::ellipsoid(base + rtRotY(glm::vec3(0.0f, 105.0f, 45.0f), s, c), glm::vec3(14.0f, 32.0f, 14.0f), b.yaw, kRTStagColour));
	// the legs: two thin ellipsoids, enough to cast a believable shadow
	out.push_back(RTPrim::ellipsoid(base + rtRotY(glm::vec3(0.0f, 25.0f, 0.0f), s, c), glm::vec3(20.0f, 26.0f, 42.0f), b.yaw, kRTStagColour));
}

static void updateCameraPosition()
{
	eye_center.x = lookat.x + viewDistance *
		cos(viewPolar) * cos(viewAzimuth);

	eye_center.y = lookat.y + viewDistance *
		sin(viewPolar);

	eye_center.z = lookat.z + viewDistance *
		cos(viewPolar) * sin(viewAzimuth);
}

int main(void)
{
	// Initialise GLFW
	if (!glfwInit())
	{
		std::cerr << "Failed to initialize GLFW." << std::endl;
		return -1;
	}

	glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
	glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
	glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE); // For MacOS
	glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

	// Open a window and create its OpenGL context
	window = glfwCreateWindow(windowWidth, windowHeight, "Final Project", NULL, NULL);
	if (window == NULL)
	{
		std::cerr << "Failed to open a GLFW window." << std::endl;
		glfwTerminate();
		return -1;
	}
	glfwMakeContextCurrent(window);

	// Ensure we can capture the escape key being pressed below
	glfwSetInputMode(window, GLFW_STICKY_KEYS, GL_TRUE);
	glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
	glfwSetKeyCallback(window, key_callback);
	glfwSetCursorPosCallback(window, cursor_callback);

	// Load OpenGL functions, gladLoadGL returns the loaded version, 0 on error.
	int version = gladLoadGL(glfwGetProcAddress);
	GLint maxTextureSize;
	glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maxTextureSize);

	std::cout << "Maximum texture size: "
			  << maxTextureSize << '\n';

	if (version == 0)
	{
		std::cerr << "Failed to initialize OpenGL context." << std::endl;
		return -1;
	}

	// Background
	glClearColor(fogColor.r, fogColor.g, fogColor.b, 1.0f);

	glEnable(GL_DEPTH_TEST);
	glEnable(GL_CULL_FACE);

	SkyBox skybox;
	skybox.initialize(glm::vec3(0.0f),glm::vec3(500.0f));

	Plane ground;
	ground.initialize(glm::vec3(0.0f),glm::vec3(1000.0f,1.0f,1000.0f), "../final_project/ground.png", 250.0f);

	Pond pond;
	pond.initialize();

	ShadowMap shadow;
	shadow.initialize();

	Bloom bloom;
	bloom.initialize();

	SSAO ssao;
	ssao.initialize();

	// Ray tracer: the sky as pixels (the ponds reflect it), the average colour of the ground, the worker threads,
	// and the two textures that carry the traced images to the shaders (units 6 and 7)
	{
		int w, h, channels;
		unsigned char *img = stbi_load("../final_project/sky.png", &w, &h, &channels, 3);
		if (img) {
			rtSky.pixels.assign(img, img + (size_t)w * h * 3);
			rtSky.width = w; rtSky.height = h;
			memcpy(rtSky.cubeVertices, skybox.vertex_buffer_data, sizeof(rtSky.cubeVertices));
			memcpy(rtSky.cubeUVs, skybox.uv_buffer_data, sizeof(rtSky.cubeUVs));
			stbi_image_free(img);
		} else {
			std::cerr << "Ray tracer: could not load the sky, reflections will use the fog colour" << std::endl;
		}
		img = stbi_load("../final_project/ground.png", &w, &h, &channels, 3);
		if (img) {
			glm::dvec3 sum(0.0);
			for (size_t i = 0; i < (size_t)w * h; ++i) sum += glm::dvec3(img[3 * i], img[3 * i + 1], img[3 * i + 2]);
			rtGroundAlbedo = glm::vec3(sum / (255.0 * w * h));
			stbi_image_free(img);
		}
	}
	RayTracer rayTracer;
	{
		unsigned hardware = std::thread::hardware_concurrency();
		unsigned threads = std::max(1u, hardware > 2 ? hardware - 1 : 1u);		// leave one core for OpenGL and the window
		rayTracer.start(threads);
		std::cout << "Ray tracer: " << threads << " worker thread(s)" << std::endl;
	}
	glGenTextures(1, &rtReflectionTex);
	glGenTextures(1, &rtShadowTex);
	for (GLuint tex : { rtReflectionTex, rtShadowTex }) {
		glBindTexture(GL_TEXTURE_2D, tex);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	}
	int rtTextureWidth = 0, rtTextureHeight = 0;			// size of the two textures
	bool rtJobRunning = false;							// a job was started and its image has not been picked up yet
	glm::mat4 rtJobViewProj(1.0f);						// the camera of that job
	glm::vec3 rtJobEye(0.0f);
	GBufferReadback rtReadback;							// the G-buffer, shrunk and read back for the ray tracer
	unsigned long rtImages = 0;							// finished images, for the title bar
	std::shared_ptr<const RTScene> rtScene;				// the static part of the scene, rebuilt with the cells

	// Assets: every model in kModels is loaded once. Models of the same type are variants, the generator picks
	// one at random for each prop. Their real size is measured, so the generator can space them by it.
	Model models[kModelCount];
	const char *typeNames[ASSET_COUNT] = { "pine", "lantern", "rock", "clover", "grass", "fern", "mushroom" };
	for (int i = 0; i < kModelCount; ++i) {
		models[i].initialize(kModels[i].file, kModels[i].baseScale);
		if (!models[i].loaded) {
			std::cerr << "Skipping " << kModels[i].file << std::endl;
			continue;
		}
		typeSlots[kModels[i].type].push_back(i);

		glm::vec3 size = models[i].worldSize();
		if (size.x > 0.0f && size.z > 0.0f) modelSize[i] = size;
		modelBoundsMin[i] = models[i].boundsMin * models[i].baseScale;
		modelBoundsMax[i] = models[i].boundsMax * models[i].baseScale;
		std::cout << "Model size (world units) " << typeNames[kModels[i].type] << " " << kModels[i].file << ": "
				  << modelSize[i].x << " x " << modelSize[i].y << " x " << modelSize[i].z << std::endl;

		// The pines, rocks and the lantern go to the ray tracer as real triangles (the stags are stand-in shapes)
		if (kModels[i].type == ASSET_PINE || kModels[i].type == ASSET_ROCK || kModels[i].type == ASSET_LANTERN) {
			models[i].buildRTMesh();
			std::cout << "Ray tracer triangles " << kModels[i].file << ": " << models[i].rtMesh->prims.size() << std::endl;
		}

		// The lantern glows (its glTF emissive texture, brightness lanternGlow) and carries the light
		if (kModels[i].type == ASSET_LANTERN) {
			models[i].emissiveStrength = lanternGlow;
			models[i].setLightNode("LanternPole_Lantern");
			std::cout << "Lantern light at (" << models[i].lightLocal.x << ", " << models[i].lightLocal.y
					  << ", " << models[i].lightLocal.z << ") in the lantern's own units" << std::endl;
		}
	}
	for (int t = 0; t < ASSET_COUNT; ++t)
		std::cout << typeSlots[t].size() << " variant(s) of " << typeNames[t] << " loaded" << std::endl;


	// The world: generated cell by cell around the camera (see generateCell). The lists are rebuilt when the
	// camera enters a new cell; the draw lists are rebuilt every frame from them.
	std::vector<PropInstance> worldProps;
	std::vector<PondInstance> worldPonds;
	std::vector<PropInstance> visibleProps;
	std::vector<PropInstance> shadowCasters;
	bool cellsLoaded = false;
	int loadedCellX = 0, loadedCellZ = 0;

	MyBot stag;
	stag.initialize("../final_project/model/Stag/stag.gltf");

	// The stags of the loaded cells, and what each one is doing (see StagBehaviour). A stag keeps its state
	// while its cell stays loaded. One model and skeleton is shared: it is posed again for each stag.
	std::vector<StagSpawn> worldStags;
	std::map<std::pair<int, int>, StagBehaviour> stagStates;
	std::vector<StagBehaviour *> visibleStags;

	// Camera setup
	eye_center = glm::vec3(0.0f, 150.0f, 800.0f);

	viewAzimuth = -glm::half_pi<float>();
	viewPolar = 0.0f;

	lookat = eye_center + getCameraDirection();

	glm::mat4 viewMatrix, projectionMatrix;
	glm::float32 FoV = 80.0f;
	glm::float32 zNear = 1.0f;		// 1 rather than 0.1: far better depth precision, so the water does not flicker against the ground
	glm::float32 zFar = 2000.0f;

	projectionMatrix = glm::perspective(
		glm::radians(FoV),
		(float)windowWidth / windowHeight,
		zNear,
		zFar
	);

	// Time and frame rate tracking (as in lab 4)
	double lastTime = glfwGetTime();
	float fTime = 0.0f;			// Time for measuring fps
	unsigned long frames = 0;

	do
	{
		// Update states for animation
		double currentTime = glfwGetTime();
		float deltaTime = float(currentTime - lastTime);
		lastTime = currentTime;

		// Infinite scene: generate the cells around the camera when it enters a new cell
		int camCellX = (int)floor(eye_center.x / cellSize);
		int camCellZ = (int)floor(eye_center.z / cellSize);
		if (!cellsLoaded || camCellX != loadedCellX || camCellZ != loadedCellZ) {
			loadCells(camCellX, camCellZ, worldProps, worldPonds, worldStags);

			// Keep the state of the stags that are still loaded, start the new ones, forget the ones that are gone
			std::map<std::pair<int, int>, StagBehaviour> kept;
			for (const StagSpawn &sp : worldStags) {
				std::pair<int, int> key(sp.cx, sp.cz);
				auto found = stagStates.find(key);
				if (found != stagStates.end()) {
					kept[key] = found->second;
				} else {
					StagBehaviour b;
					b.init(sp);
					kept[key] = b;
				}
			}
			stagStates.swap(kept);
			rtScene = buildRTScene(worldProps, models);
			loadedCellX = camCellX;
			loadedCellZ = camCellZ;
			cellsLoaded = true;
		}

		viewMatrix = glm::lookAt(eye_center, lookat, up);
		currentView = viewMatrix;
		glm::mat4 vp = projectionMatrix * viewMatrix;

		// Shadow camera: orthographic, looking along the moonlight, centred on the camera
		glm::vec3 lightUpVector = (fabs(moonDirection.y) > 0.99f) ? glm::vec3(0.0f, 0.0f, -1.0f) : glm::vec3(0.0f, 1.0f, 0.0f);
		glm::mat4 lightView0 = glm::lookAt(moonDirection * lightDistance, glm::vec3(0.0f), lightUpVector);
		glm::vec4 shadowCentre = lightView0 * glm::vec4(eye_center.x, 0.0f, eye_center.z, 1.0f);
		float texelSize = 2.0f * shadowExtent / shadowMapWidth;
		// Snap to whole shadow texels so the shadows do not shimmer when the camera moves.
		// The last term keeps the depth range centred on the camera, however far it has walked.
		glm::vec3 shift(-glm::round(shadowCentre.x / texelSize) * texelSize,
						-glm::round(shadowCentre.y / texelSize) * texelSize,
						-lightDistance - shadowCentre.z);
		glm::mat4 lightView = glm::translate(glm::mat4(1.0f), shift) * lightView0;
		glm::mat4 lightProjection = glm::ortho(-shadowExtent, shadowExtent, -shadowExtent, shadowExtent, depthNear, depthFar);
		glm::mat4 lightVP = lightProjection * lightView;

		float cullDistance = fogEnabled ? fogEnd + kFogCullMargin : 1.0e9f;
		buildDrawLists(worldProps, eye_center, getCameraDirection(), lightView, cullDistance, visibleProps, shadowCasters);
		gatherLanternLights(worldProps, models, eye_center);

		// Move every loaded stag, and keep the ones that are close enough to be seen
		visibleStags.clear();
		for (auto &entry : stagStates) {
			StagBehaviour &b = entry.second;
			if (playAnimation) b.update(deltaTime * playbackSpeed, stag);
			if (glm::distance(b.position, glm::vec2(eye_center.x, eye_center.z)) < cullDistance) visibleStags.push_back(&b);
		}
		// Draw them: pose the skeleton for each stag, then draw it (the pass is the same as for the other models)
		auto drawStags = [&](int pass, const glm::mat4 &viewProj) {
			for (StagBehaviour *b : visibleStags) {
				stag.update(b->clip(), b->clipTime);
				stag.render(viewProj, lightVP, b->matrix(), pass, shadow.depthTextureID, moonDirection);
			}
		};

		// Ray tracing. The worker threads trace one image at a time in the background. When it is finished it goes
		// to the GPU (two small textures). The next one is started after the G-buffer pass below. OpenGL never waits
		// for the tracing.
		int rtFbW, rtFbH;
		glfwGetFramebufferSize(window, &rtFbW, &rtFbH);
		if (!rayTraceEnabled) {
			rtLayerValid = false;
			if (rayTracer.idle()) rtJobRunning = false;
		} else if (rtJobRunning && rayTracer.idle()) {
			// A finished image: it goes to the GPU, and the shaders use it from now on
			int w = rayTracer.frame.width, h = rayTracer.frame.height;
			if (w != rtTextureWidth || h != rtTextureHeight) {
				glBindTexture(GL_TEXTURE_2D, rtReflectionTex);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, w, h, 0, GL_RGBA, GL_FLOAT, nullptr);
				glBindTexture(GL_TEXTURE_2D, rtShadowTex);
				glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, w, h, 0, GL_RGBA, GL_FLOAT, nullptr);
				rtTextureWidth = w; rtTextureHeight = h;
			}
			glBindTexture(GL_TEXTURE_2D, rtReflectionTex);
			glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_FLOAT, rayTracer.reflection.data());
			glBindTexture(GL_TEXTURE_2D, rtShadowTex);
			glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_FLOAT, rayTracer.shadow.data());
			rtLayerViewProj = rtJobViewProj;
			rtLayerEye = rtJobEye;
			rtLayerValid = true;
			rtJobRunning = false;
			++rtImages;
			rtWaterPixels = rtGroundPixels = 0;
			for (size_t i = 0; i < rayTracer.reflection.size(); i += 4) rtWaterPixels += rayTracer.reflection[i + 3] > 0.5f;
			for (size_t i = 0; i < rayTracer.shadow.size(); i += 4) rtGroundPixels += rayTracer.shadow[i + 1] > 0.5f && rayTracer.shadow[i + 3] < 0.5f;
		}
		glActiveTexture(GL_TEXTURE6);
		glBindTexture(GL_TEXTURE_2D, rtReflectionTex);
		glActiveTexture(GL_TEXTURE7);
		glBindTexture(GL_TEXTURE_2D, rtShadowTex);
		glActiveTexture(GL_TEXTURE0);

		// Pass 1: render shadow casters from the light's point of view
		shadow.begin();
		drawStags(1, vp);

		drawProps(models, shadowCasters, vp, lightVP, 1, shadow.depthTextureID, moonDirection);

		int fbWidth, fbHeight;
		glfwGetFramebufferSize(window, &fbWidth, &fbHeight);
		shadow.end(fbWidth, fbHeight);
		screenSize = glm::vec2((float)fbWidth, (float)fbHeight);

		// Ambient occlusion: draw the position and normal of everything the camera sees into the G-buffer,
		// then work out and blur the occlusion. The lit pass below reads the result (texture unit 5).
		ssao.ensure(fbWidth, fbHeight);
		bool startRayTraceJob = rayTraceEnabled && rtScene && rtFbW > 0 && rtFbH > 0 && !rtJobRunning && rayTracer.idle();
		if (startRayTraceJob) {
			// The ray tracer's own view of the scene: the same camera, but a wider field of view, drawn at the ray
			// traced image's resolution. Scaling [0][0] and [1][1] of the projection matrix (1 / tan of the half angle)
			// by 1 / margin makes tan of the half angle margin times bigger, and the same number of pixels per
			// unit of tan as the window keeps the detail the same. Only the projection changes. The view matrix is
			// the same, so the view-space positions it stores are the same ones the window would have.
			int rtW = (int)std::ceil((float)rtFbW / rayTraceDownscale * kRTViewMargin);
			int rtH = (int)std::ceil((float)rtFbH / rayTraceDownscale * kRTViewMargin);
			glm::mat4 rtProjection = projectionMatrix;
			rtProjection[0][0] /= kRTViewMargin;
			rtProjection[1][1] /= kRTViewMargin;
			glm::mat4 rtVP = rtProjection * viewMatrix;

			ground.position = glm::vec3(floor(eye_center.x), 0.0f, floor(eye_center.z));
			rtReadback.ensure(rtW, rtH);
			rtReadback.beginGeometry();
			ground.renderGeometry(rtVP);
			pond.renderGeometry(rtVP, viewMatrix, worldPonds);
			drawStags(3, rtVP);
			drawProps(models, visibleProps, rtVP, lightVP, 3, shadow.depthTextureID, moonDirection);

			// Start the next ray traced image with the camera as it is now
			RTFrame job;
			job.scene = rtScene;
			// The stags: real triangles in their current pose for the ones near the camera (skinned on the CPU),
			// the three ellipsoids for the ones further away, which are mostly fog anyway
			int stagMeshes = 0;
			for (StagBehaviour *b : visibleStags) {
				glm::vec2 d = b->position - glm::vec2(eye_center.x, eye_center.z);
				if (glm::dot(d, d) < kRTStagMeshRange * kRTStagMeshRange && stagMeshes < kRTStagMeshMax) {
					stag.update(b->clip(), b->clipTime);
					std::shared_ptr<RTMesh> mesh = stag.buildPosedRTMesh();
					static bool told = false;
					if (!told) { told = true; std::cout << "Ray tracer stag triangles: " << mesh->prims.size() << std::endl; }
					if (!mesh->prims.empty()) {
						job.dynamicPrims.push_back(RTPrim::instance(mesh.get(), b->matrix(), kRTStagColour, 0.0f));
						job.dynamicMeshes.push_back(std::move(mesh));
						++stagMeshes;
						continue;
					}
				}
				addStagPrims(*b, job.dynamicPrims);
			}
			job.width = rtW;
			job.height = rtH;
			rtReadback.read(job.gPosition, job.gNormal);
			job.invView = glm::inverse(viewMatrix);
			job.eye = eye_center;
			job.lightDir = moonDirection;
			job.lightIntensity = lightIntensity;
			job.lanterns = lanternLights;
			job.lanternColour = lanternColour * lanternIntensity;
			job.lanternSoftness = lanternSoftness;
			job.lanternRange = lanternRange;
			job.fogColor = fogColor;
			job.fogStart = fogEnabled ? fogEnd * fogStartRatio : 0.0f;
			job.fogEnd = fogEnabled ? fogEnd : 1.0e9f;
			job.mistAmount = fogEnabled ? mistAmount : 0.0f;
			job.mistFalloff = mistFalloff;
			job.maxDistance = fogEnabled ? fogEnd + kFogCullMargin : 4000.0f;
			rtJobViewProj = rtVP;
			rtJobEye = eye_center;
			rtJobRunning = true;
			rayTracer.startJob(std::move(job));
			glBindFramebuffer(GL_FRAMEBUFFER, 0);			// back to the window
			glViewport(0, 0, fbWidth, fbHeight);
		}
		if (ssaoEnabled) {
			// Ambient occlusion: draw what the window sees into the G-buffer
			ground.position = glm::vec3(floor(eye_center.x), 0.0f, floor(eye_center.z));
			ssao.beginGeometry();
			ground.renderGeometry(vp);
			pond.renderGeometry(vp, viewMatrix, worldPonds);
			drawStags(3, vp);
			drawProps(models, visibleProps, vp, lightVP, 3, shadow.depthTextureID, moonDirection);
			ssao.end(projectionMatrix);
		}
		ssao.bindResult();

		// Pass 2: render the scene from the camera, into the HDR framebuffer (cleared to the fog colour)
		bloom.begin(fbWidth, fbHeight, displayToHDR(fogColor));

		skybox.position = eye_center;
		ground.position = glm::vec3(floor(eye_center.x), 0.0f, floor(eye_center.z));

		glDepthMask(GL_FALSE);			// the sky must never hide the ground or models
		skybox.render(vp);
		glDepthMask(GL_TRUE);

		ground.render(vp, lightVP, shadow.depthTextureID, moonDirection);
		pond.render(vp, worldPonds, moonDirection, (float)glfwGetTime());
		drawStags(2, vp);
		drawProps(models, visibleProps, vp, lightVP, 2, shadow.depthTextureID, moonDirection);

		// Pass 3: blur the bright parts and draw scene + glow to the window
		bloom.end();

		// FPS tracking: count frames over a couple of seconds and take the average
		frames++;
		fTime += deltaTime;
		if (fTime > 2.0f) {
			float fps = frames / fTime;
			float rtFps = rtImages / fTime;
			frames = 0;
			fTime = 0;

			std::stringstream stream;
			stream << std::fixed << std::setprecision(2) << "Final Project | Frames per second (FPS): " << fps
				   << " | Bloom: " << (bloomEnabled ? "on" : "off")
				   << " | SSAO: " << (ssaoEnabled ? "on" : "off");
			if (rayTraceEnabled)
				stream << " | Ray tracing: " << std::setprecision(1) << rtFps << " images/s, "
					   << rayTracer.frame.width << "x" << rayTracer.frame.height
					   << " | water px: " << rtWaterPixels << ", ground px: " << rtGroundPixels;
			else
				stream << " | Ray tracing: off";
			rtImages = 0;
			glfwSetWindowTitle(window, stream.str().c_str());
		}

		// Swap buffers
		glfwSwapBuffers(window);
		glfwPollEvents();

	} // Check if the ESC key was pressed or the window was closed
	while (!glfwWindowShouldClose(window));

	// Clean up
	//for (int i=0;i<buildings.size();i++) {
	//	buildings[i].cleanup();
	//}

	stag.cleanup();
	for (int i = 0; i < kModelCount; ++i) {
		models[i].cleanup();
	}
	shadow.cleanup();
	bloom.cleanup();
	ssao.cleanup();
	ground.cleanup();
	pond.cleanup();
	skybox.cleanup();
	rtReadback.cleanup();
	glDeleteTextures(1, &rtReflectionTex);
	glDeleteTextures(1, &rtShadowTex);

	// Close OpenGL window and terminate GLFW
	glfwTerminate();

	return 0;
}


static glm::vec3 getCameraDirection()
{
	glm::vec3 direction;

	direction.x = cos(viewPolar) * cos(viewAzimuth);
	direction.y = sin(viewPolar);
	direction.z = cos(viewPolar) * sin(viewAzimuth);

	return glm::normalize(direction);
}


// Is called whenever a key is pressed/released via GLFW
void key_callback(GLFWwindow *window, int key, int scancode, int action, int mode)
{
	if (key == GLFW_KEY_R && action == GLFW_PRESS)
	{
		viewAzimuth = 0.f;
		viewPolar = 0.f;
		eye_center.x = lookat.x + viewDistance * cos(viewPolar) * cos(viewAzimuth);
		eye_center.y = lookat.y + viewDistance * sin(viewPolar);
		eye_center.z = lookat.z + viewDistance * cos(viewPolar) * sin(viewAzimuth);
		std::cout << "Reset." << std::endl;
	}

	const float cameraSpeed = 10.0f;

	glm::vec3 forward = getCameraDirection();

	// Ground-plane forward movement
	glm::vec3 horizontalForward = glm::normalize(
		glm::vec3(forward.x, 0.0f, forward.z)
	);

	// Horizontal right direction
	glm::vec3 right = glm::normalize(
		glm::cross(horizontalForward, up)
	);

	// W - forwards
	if (key == GLFW_KEY_W && (action == GLFW_REPEAT || action == GLFW_PRESS))
	{
		eye_center += horizontalForward * cameraSpeed;
	}

	// S - backwards
	if (key == GLFW_KEY_S && (action == GLFW_REPEAT || action == GLFW_PRESS))
	{
		eye_center -= horizontalForward * cameraSpeed;
	}

	// A - left
	if (key == GLFW_KEY_A && (action == GLFW_REPEAT || action == GLFW_PRESS))
	{
		eye_center -= right * cameraSpeed;
	}

	// D - right
	if (key == GLFW_KEY_D && (action == GLFW_REPEAT || action == GLFW_PRESS))
	{
		eye_center += right * cameraSpeed;
	}

	lookat = eye_center + getCameraDirection();

	// Light controls: E / Q make the moonlight brighter / dimmer
	if (key == GLFW_KEY_E && (action == GLFW_REPEAT || action == GLFW_PRESS))
		lightIntensity *= 1.05f;

	if (key == GLFW_KEY_Q && (action == GLFW_REPEAT || action == GLFW_PRESS))
		lightIntensity *= 0.95f;

	// Animation controls (from lab 4)
	if (key == GLFW_KEY_SPACE && action == GLFW_PRESS)
		playAnimation = !playAnimation;

	// Fog controls: F toggles, [ and ] change how far you can see
	if (key == GLFW_KEY_F && action == GLFW_PRESS)
		fogEnabled = !fogEnabled;

	if (key == GLFW_KEY_LEFT_BRACKET && (action == GLFW_REPEAT || action == GLFW_PRESS))
		fogEnd = std::max(fogEnd - 50.0f, 200.0f);

	if (key == GLFW_KEY_RIGHT_BRACKET && (action == GLFW_REPEAT || action == GLFW_PRESS))
		fogEnd = std::min(fogEnd + 50.0f, 1800.0f);

	// Ambient occlusion: O toggles
	if (key == GLFW_KEY_O && action == GLFW_PRESS)
		ssaoEnabled = !ssaoEnabled;

	// Ray tracing: T toggles (compare the frame rate), U changes the resolution of the ray traced image (1/2, 1/4, 1/8)
	if (key == GLFW_KEY_T && action == GLFW_PRESS)
		rayTraceEnabled = !rayTraceEnabled;

	if (key == GLFW_KEY_K && action == GLFW_PRESS)
		rtShadowOnly = !rtShadowOnly;

	if (key == GLFW_KEY_V && action == GLFW_PRESS)
		rtDebugView = !rtDebugView;

	if (key == GLFW_KEY_U && action == GLFW_PRESS)
		rayTraceDownscale = (rayTraceDownscale == 2) ? 4 : (rayTraceDownscale == 4) ? 8 : 2;

	// Bloom controls: B toggles (compare the frame rate), , and . change the glow, - and = change the exposure
	if (key == GLFW_KEY_B && action == GLFW_PRESS)
		bloomEnabled = !bloomEnabled;

	if (key == GLFW_KEY_COMMA && (action == GLFW_REPEAT || action == GLFW_PRESS))
		bloomStrength = std::max(bloomStrength - 0.05f, 0.0f);

	if (key == GLFW_KEY_PERIOD && (action == GLFW_REPEAT || action == GLFW_PRESS))
		bloomStrength = std::min(bloomStrength + 0.05f, 3.0f);

	if (key == GLFW_KEY_MINUS && (action == GLFW_REPEAT || action == GLFW_PRESS))
		exposure = std::max(exposure * 0.97f, 0.1f);

	if (key == GLFW_KEY_EQUAL && (action == GLFW_REPEAT || action == GLFW_PRESS))
		exposure = std::min(exposure * 1.03f, 5.0f);

	if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS)
		glfwSetWindowShouldClose(window, GL_TRUE);
}


static void cursor_callback(GLFWwindow* window, double xpos, double ypos)
{
	if (firstMouse)
	{
		lastX = (float)xpos;
		lastY = (float)ypos;
		firstMouse = false;
		return;
	}

	float xoffset = (float)xpos - lastX;
	float yoffset = lastY - (float)ypos;

	lastX = (float)xpos;
	lastY = (float)ypos;

	const float sensitivity = 0.002f;

	viewAzimuth += xoffset * sensitivity;
	viewPolar += yoffset * sensitivity;

	viewPolar = glm::clamp(
		viewPolar,
		glm::radians(-89.0f),
		glm::radians(89.0f)
	);

	lookat = eye_center + getCameraDirection();
}