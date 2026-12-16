#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <render/shader.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb/stb_image.h>

#include <vector>
#include <iostream>
#define _USE_MATH_DEFINES
#include <math.h>

#include <random>

static GLFWwindow *window;
static void key_callback(GLFWwindow *window, int key, int scancode, int action, int mode);

static glm::vec3 eye_center;
static glm::vec3 lookat;
static glm::vec3 up(0, 1, 0);

static float viewAzimuth = -0.4f;
static float viewPolar = 0.4f;
static float viewDistance = 600.0f;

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
		programID = LoadShadersFromFile("../final_project/box.vert", "../final_project/box.frag");
		if (programID == 0)
		{
			std::cerr << "Failed to load shaders." << std::endl;
		}

		// Get a handle for our "MVP" uniform
		mvpMatrixID = glGetUniformLocation(programID, "MVP");

        // TODO: Load a texture
        // --------------------
		textureID = LoadTextureSkyBox("../final_project/moon.png");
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

		glEnableVertexAttribArray(0);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glEnableVertexAttribArray(1);
		glBindBuffer(GL_ARRAY_BUFFER, colorBufferID);
		glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBufferID);

		// TODO: Model transform
		// -----------------------
        glm::mat4 modelMatrix = glm::mat4();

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

struct Plane {
	glm::vec3 position;		// Position of the box
	glm::vec3 scale;		// Size of the box in each axis
	const char *texture;

	GLfloat vertex_buffer_data[12] = {
		-1.0f, -1.0f, -1.0f,
		1.0f, -1.0f, -1.0f,
		1.0f, -1.0f, 1.0f,
		-1.0f, -1.0f, 1.0f,
	};

	GLfloat color_buffer_data[12] = {
		0.03f, 0.04f, 0.09f,
		0.03f, 0.04f, 0.09f,
		0.03f, 0.04f, 0.09f,
		0.03f, 0.04f, 0.09f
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
	GLuint mvpMatrixID;
	GLuint textureSamplerID;
	GLuint programID;

	void initialize(glm::vec3 position, glm::vec3 scale)
	{
		this->position = position;
		this->scale = scale;

		// Create a vertex array object
		glGenVertexArrays(1, &vertexArrayID);
		glBindVertexArray(vertexArrayID);

		// Create a vertex buffer object to store the vertex data
		glGenBuffers(1, &vertexBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glBufferData(GL_ARRAY_BUFFER, sizeof(vertex_buffer_data), vertex_buffer_data, GL_STATIC_DRAW);

		glGenBuffers(1, &colorBufferID);
		glBindBuffer(GL_ARRAY_BUFFER, colorBufferID);
		glBufferData(GL_ARRAY_BUFFER, sizeof(color_buffer_data), color_buffer_data, GL_STATIC_DRAW);

		glGenBuffers(1, &indexBufferID);
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBufferID);
		glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(index_buffer_data), index_buffer_data, GL_STATIC_DRAW);

		programID = LoadShadersFromFile("../final_project/plane.vert", "../final_project/plane.frag");

		mvpMatrixID = glGetUniformLocation(programID, "MVP");
	}

	void render(glm::mat4 cameraMatrix)
	{
		glUseProgram(programID);

		glEnableVertexAttribArray(0);
		glBindBuffer(GL_ARRAY_BUFFER, vertexBufferID);
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glEnableVertexAttribArray(1);
		glBindBuffer(GL_ARRAY_BUFFER, colorBufferID);
		glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, 0);

		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBufferID);

		glm::mat4 modelMatrix = glm::mat4();
		modelMatrix = glm::translate(modelMatrix, position);
		modelMatrix = glm::scale(modelMatrix, scale);

		glm::mat4 mvp = cameraMatrix * modelMatrix;
		glUniformMatrix4fv(mvpMatrixID, 1, GL_FALSE, &mvp[0][0]);
		glDrawElements(
			GL_TRIANGLES,      // mode
			6,    			   // number of indices
			GL_UNSIGNED_INT,   // type
			(void*)0           // element array buffer offset
		);

		glDisableVertexAttribArray(0);
		glDisableVertexAttribArray(1);
	}

	void cleanup() {
		glDeleteBuffers(1, &vertexBufferID);
		glDeleteBuffers(1, &colorBufferID);
		glDeleteBuffers(1, &indexBufferID);
		glDeleteVertexArrays(1, &vertexArrayID);
		glDeleteProgram(programID);
	}

};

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
	window = glfwCreateWindow(1024, 768, "Lab 2", NULL, NULL);
	if (window == NULL)
	{
		std::cerr << "Failed to open a GLFW window." << std::endl;
		glfwTerminate();
		return -1;
	}
	glfwMakeContextCurrent(window);

	// Ensure we can capture the escape key being pressed below
	glfwSetInputMode(window, GLFW_STICKY_KEYS, GL_TRUE);
	glfwSetKeyCallback(window, key_callback);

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
	glClearColor(0.6f, 0.7f, 0.9f, 1.0f);

	glEnable(GL_DEPTH_TEST);
	glEnable(GL_CULL_FACE);

	SkyBox skybox;
	skybox.initialize(glm::vec3(0.0f),glm::vec3(500.0f));

	Plane ground;
	ground.initialize(glm::vec3(0.0f),glm::vec3(1000.0f,1.0f,1000.0f));

	// Camera setup
	eye_center.x = lookat.x + viewDistance * cos(viewPolar) * cos(viewAzimuth);
	eye_center.y = lookat.y + viewDistance * sin(viewPolar);
	eye_center.z = lookat.z + viewDistance * cos(viewPolar) * sin(viewAzimuth);

	glm::mat4 viewMatrix, projectionMatrix;
	glm::float32 FoV = 80.0f;
	glm::float32 zNear = 0.1f;
	glm::float32 zFar = 2000.0f;

	projectionMatrix = glm::perspective(
		glm::radians(FoV),
		4.0f / 3.0f,
		zNear,
		zFar
	);

	do
	{
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

		viewMatrix = glm::lookAt(eye_center, lookat, up);
		glm::mat4 vp = projectionMatrix * viewMatrix;


		skybox.position = eye_center;
		ground.position = glm::vec3(floor(eye_center.x),0.0f,floor(eye_center.z));

		skybox.render(vp);

		ground.render(vp);


		// Swap buffers
		glfwSwapBuffers(window);
		glfwPollEvents();

	} // Check if the ESC key was pressed or the window was closed
	while (!glfwWindowShouldClose(window));

	// Clean up
	//for (int i=0;i<buildings.size();i++) {
	//	buildings[i].cleanup();
	//}

	skybox.cleanup();
	//ground.cleanup();

	// Close OpenGL window and terminate GLFW
	glfwTerminate();

	return 0;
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

	if (key == GLFW_KEY_UP && (action == GLFW_REPEAT || action == GLFW_PRESS))
	{
		viewPolar -= 0.1f;
		eye_center.y = lookat.y + viewDistance * sin(viewPolar);
	}

	if (key == GLFW_KEY_DOWN && (action == GLFW_REPEAT || action == GLFW_PRESS))
	{
		viewPolar += 0.1f;
		eye_center.y = lookat.y + viewDistance * sin(viewPolar);
	}

	if (key == GLFW_KEY_LEFT && (action == GLFW_REPEAT || action == GLFW_PRESS))
	{
		viewAzimuth -= 0.1f;
		eye_center.x = lookat.x + viewDistance * cos(viewPolar) * cos(viewAzimuth);
		eye_center.z = lookat.z + viewDistance * cos(viewPolar) * sin(viewAzimuth);
	}

	if (key == GLFW_KEY_RIGHT && (action == GLFW_REPEAT || action == GLFW_PRESS))
	{
		viewAzimuth += 0.1f;
		eye_center.x = lookat.x + viewDistance * cos(viewPolar) * cos(viewAzimuth);
		eye_center.z = lookat.z + viewDistance * cos(viewPolar) * sin(viewAzimuth);
	}

	if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS)
		glfwSetWindowShouldClose(window, GL_TRUE);
}
