#pragma once
// ===========================================================================
// CPU ray tracer for the final project: mirror reflection in the ponds and soft shadows on the ground.
// This file is the interface. The code is in raytracer.cpp. Nothing here depends on OpenGL: the main program
// describes the scene (RTScene), hands over what the camera sees (RTFrame, filled from the G-buffer) and gets two
// images back that it uploads as textures.
//
// The structure follows smallpt (Kevin Beason, https://www.kevinbeason.com/smallpt/) and
// Ray Tracing in One Weekend (Peter Shirley, https://raytracing.github.io):
//   RTRay            origin and direction
//   Refl_t           the kind of surface (smallpt: DIFF, SPEC, REFR. Here DIFF and EMIT: the mirror is the water)
//   RTPrim           a shape with intersect(ray) that returns the distance, or 0 for a miss (smallpt's Sphere)
//   rtIntersect()    the closest hit of a ray in the scene (smallpt loops over all spheres, here a BVH does it)
//   rtRadiance()     the colour that comes back along a ray
//   RayTracer        the image loop. smallpt: "#pragma omp parallel for schedule(dynamic, 1)". Here: worker threads that
//                    take the next free row from an atomic counter, which is the same dynamic schedule.
// It is not a path tracer: no diffuse bounces. The water is a mirror (RTIOW's metal: r = v - 2 (v.n) n), and shadow
// rays go to random points on the moon, which is a small disc (an area light), so shadows get soft edges.
// ===========================================================================
#include <glm/glm.hpp>
#include <vector>
#include <memory>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <chrono>
#include <cstdint>

struct RTRay { glm::vec3 o, d; };

enum Refl_t { DIFF, EMIT };
enum RTShape { RT_ELLIPSOID, RT_CONE, RT_TRIANGLE, RT_INSTANCE };

struct RTMesh;

// Rotate a vector about the Y axis (s = sin of the angle, c = cos)
inline glm::vec3 rtRotY(const glm::vec3 &v, float s, float c) {
	return glm::vec3(c * v.x + s * v.z, v.y, -s * v.x + c * v.z);
}

// An image whose alpha channel cuts the shape of leaves and needles out of their triangles (glTF alphaMode MASK)
struct RTTexture {
	std::vector<unsigned char> pixels;
	int width = 0, height = 0, channels = 4;
	float alpha(const glm::vec2 &uv) const;
};

struct RTPrim {
	RTShape shape = RT_ELLIPSOID;
	Refl_t refl = DIFF;
	glm::vec3 albedo = glm::vec3(0.5f);
	glm::vec3 emission = glm::vec3(0.0f);
	bool shadowOnly = false;								// only blocks shadow rays: reflection rays pass straight through it
	float reflectivity = 0.0f;								// 0 = diffuse, otherwise how much of a mirror reflection is added (Whitted's rho_refl)

	glm::vec3 centre = glm::vec3(0.0f);		// ellipsoid: its centre. Cone: the middle of its base
	glm::vec3 radii = glm::vec3(1.0f);		// ellipsoid: the three semi-axes (before the yaw)
	float sinYaw = 0.0f, cosYaw = 1.0f;		// ellipsoid: rotation about Y
	float height = 1.0f, k = 0.5f;			// cone: height of the apex above the base, and base radius / height
	glm::vec3 v0 = glm::vec3(0.0f), e1 = glm::vec3(0.0f), e2 = glm::vec3(0.0f);		// triangle: a corner and the two edges from it
	glm::vec2 uv0 = glm::vec2(0.0f), uv1 = glm::vec2(0.0f), uv2 = glm::vec2(0.0f);		// triangle: texture coordinates of the three corners
	const RTTexture *alphaTexture = nullptr;				// triangle: if set, a hit where its alpha < alphaCutoff is not a hit
	float alphaCutoff = 0.5f;
	const RTMesh *mesh = nullptr;							// instance: the shared triangles (in the model's own space)
	glm::mat4 worldToModel = glm::mat4(1.0f);				// instance: takes a world space point to the mesh's space

	glm::vec3 boundsMin = glm::vec3(0.0f), boundsMax = glm::vec3(0.0f);

	static RTPrim ellipsoid(const glm::vec3 &centre, const glm::vec3 &radii, float yaw, const glm::vec3 &albedo);
	static RTPrim triangle(const glm::vec3 &a, const glm::vec3 &b, const glm::vec3 &c, const glm::vec3 &albedo);
	static RTPrim instance(const RTMesh *mesh, const glm::mat4 &modelToWorld, const glm::vec3 &albedo, float reflectivity);
	static RTPrim cone(const glm::vec3 &baseCentre, float height, float baseRadius, const glm::vec3 &albedo);

	// Distance along the ray to the first hit, or 0 for a miss. For an instance, 'inner' gets the triangle that was hit.
	float intersect(const RTRay &r, const RTPrim **inner = nullptr, bool anyHit = false) const;
	glm::vec3 normalAt(const glm::vec3 &p, const RTPrim *inner = nullptr) const;
};

struct RTHit {
	float t = 0.0f;
	const RTPrim *prim = nullptr;
	const RTPrim *inner = nullptr;				// when prim is an instance: the triangle of its mesh that was hit
};

// The shapes are grouped in a tree of boxes, so a ray only tests the shapes in the boxes it passes through
struct BVH {
	struct Node {
		glm::vec3 bmin, bmax;
		int left = -1, right = -1;		// children (inner node)
		int first = 0, count = 0;		// range in 'order' (leaf: count > 0)
	};
	std::vector<Node> nodes;
	std::vector<int> order;				// shape indices, arranged so that each leaf is a consecutive range

	void build(const std::vector<RTPrim> &prims);
	// Closest hit nearer than 'best' (which is updated). With anyHit, the first hit found is enough (shadow rays).
	bool intersect(const std::vector<RTPrim> &prims, const RTRay &r, float &best, RTHit &hit, bool anyHit) const;

private:
	int buildNode(const std::vector<RTPrim> &prims, int begin, int end);
};

// The triangles of one model, in the model's own space, with a BVH of their own. Every tree (or rock, or lantern) of
// that model in the world is an RT_INSTANCE: a matrix and a pointer to this, so the triangles are stored once
// and not once per tree. A ray is moved into the model's space (by the inverse matrix) and traced against this BVH.
struct RTMesh {
	std::vector<RTPrim> prims;
	BVH bvh;
	std::vector<std::unique_ptr<RTTexture>> textures;		// the prims point at these
	glm::vec3 boundsMin = glm::vec3(0.0f), boundsMax = glm::vec3(0.0f);
	void finish();
};

// The static part of the scene: trees, rocks, lantern glass. Built when the cells are generated and shared with the
// worker threads (shared_ptr to const: it is never changed once built).
struct RTScene {
	std::vector<RTPrim> prims;
	BVH bvh;
	void finish() { bvh.build(prims); }
};

// The sky as the ray tracer sees it: the same picture as the sky box, looked up on the CPU, so the ponds reflect it
struct RTSky {
	std::vector<unsigned char> pixels;
	int width = 0, height = 0;
	float cubeVertices[72];			// copied from the SkyBox, so the lookup is exactly the one the GPU does
	float cubeUVs[48];
	bool loaded() const { return width > 0; }
	glm::vec3 sample(const glm::vec3 &direction) const;		// display colour (0..1) in a direction
};
extern RTSky rtSky;
extern glm::vec3 rtGroundAlbedo;		// average colour of the ground texture

inline const float kRTGroundY = -1.0f;			// the ground quad sits at y = -1

// Everything one traced image needs. Copied from the main thread when a job starts, so the workers never read anything
// that the main thread is changing.
struct RTFrame {
	std::shared_ptr<const RTScene> scene;
	std::vector<RTPrim> dynamicPrims;			// the stags: they move, so they are not in the BVH (there are only a few)
	std::vector<std::shared_ptr<RTMesh>> dynamicMeshes;		// the posed triangles of the stags that dynamicPrims point to (kept alive with the job)

	// What the camera sees, read back from the G-buffer (one entry per pixel of the ray traced image, row 0 at the
	// bottom). View-space position, with w = 0 for the sky, 1 for a surface, 2 for water. And the view-space normal.
	int width = 1, height = 1;
	std::vector<glm::vec4> gPosition, gNormal;
	glm::mat4 invView = glm::mat4(1.0f);			// view space back to world space
	glm::vec3 eye = glm::vec3(0.0f);

	glm::vec3 lightDir = glm::vec3(0.0f, 1.0f, 0.0f);		// towards the moon
	glm::vec3 lightIntensity = glm::vec3(1.0f);
	std::vector<glm::vec3> lanterns;						// the nearest lantern lights
	glm::vec3 lanternColour = glm::vec3(1.0f);				// colour x intensity
	float lanternSoftness = 120.0f, lanternRange = 700.0f;

	glm::vec3 fogColor = glm::vec3(0.0f);
	float fogStart = 0.0f, fogEnd = 1.0e9f, mistAmount = 0.0f, mistFalloff = 0.0f;
	float maxDistance = 1.0e9f;				// ground further away than this is fully fogged: not worth tracing
};

// Worker threads. They sleep until a job (one image) is started, then every thread takes the next free row
// until there are none left. The main thread keeps drawing meanwhile and picks up the image when it is finished.
class RayTracer {
public:
	// Output of the last finished job: width x height x 4 floats each.
	//  reflection: rgb = reflected HDR colour, a = 1 where there is water
	//  shadow:     r = how much of the moon the ground point sees, g = 1 where the ground was traced, b = distance from the camera
	//              a = 1 on texels that were filled in from their neighbours (see rtFillShadowEdges), 0 where traced
	std::vector<float> reflection, shadow;
	RTFrame frame;							// the job that was started last

	~RayTracer();
	void start(unsigned threadCount);		// creates the threads
	bool idle() const { return finished.load(std::memory_order_acquire); }
	void startJob(RTFrame &&job);

private:
	void workerLoop();

	std::vector<std::thread> workers;
	std::mutex mutex;
	std::condition_variable wake;
	bool quit = false;
	unsigned jobId = 0;
	std::atomic<int> nextRow{ 0 };
	std::atomic<int> workersBusy{ 0 };
	std::atomic<bool> finished{ true };
};