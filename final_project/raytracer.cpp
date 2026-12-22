// CPU ray tracer, see raytracer.h for the overview.
#include "raytracer.h"
#include <algorithm>
#include <cmath>
#include <glm/gtc/constants.hpp>

RTSky rtSky;
glm::vec3 rtGroundAlbedo(0.30f, 0.35f, 0.22f);										// replaced by the average colour of ground.png

static const glm::vec3 kRTAmbient(0.09f, 0.105f, 0.16f);							// same as AMBIENT in the shaders
static const float kMoonAngularRadius = 0.035f;										// the moon as a disc seen from the ground: radius in radians (much bigger than the real moon, so the penumbrae are visible)
static const int kRTShadowGrid = 4;													// 4 x 4 = 16 shadow rays per ground pixel, one in each cell of the disc
static const int kRTMaxDepth = 3;													// recursion limit for reflected rays (lecture: "recursion clipping")
static const float kRTMinWeight = 0.02f;											// stop when a ray would contribute less than this to the pixel
static const int kRTReflectionShadowGrid = 2;										// 2 x 2 for a point seen in a reflection
static const float kRTWaterRimStart = 0.7f;									// how far out (0 = centre, 1 = rim) a pond point has to be for the ground behind it to get a shadow. pond.frag starts fading the water at 0.82; a margin below that covers the filtering

// ---------------------------------------------------------------------------
// Shapes
// ---------------------------------------------------------------------------
RTPrim RTPrim::ellipsoid(const glm::vec3 &c, const glm::vec3 &r, float yaw, const glm::vec3 &albedo) {
	RTPrim p;
	p.shape = RT_ELLIPSOID;
	p.centre = c; p.radii = r;
	p.sinYaw = std::sin(yaw); p.cosYaw = std::cos(yaw);
	p.albedo = albedo;
	float m = std::max(r.x, r.z);		// the yaw can turn the x and z axes in any direction
	p.boundsMin = c - glm::vec3(m, r.y, m);
	p.boundsMax = c + glm::vec3(m, r.y, m);
	return p;
}

RTPrim RTPrim::cone(const glm::vec3 &baseCentre, float height, float baseRadius, const glm::vec3 &albedo) {
	RTPrim p;
	p.shape = RT_CONE;
	p.centre = baseCentre; p.height = height; p.k = baseRadius / height;
	p.albedo = albedo;
	p.boundsMin = baseCentre - glm::vec3(baseRadius, 0.0f, baseRadius);
	p.boundsMax = baseCentre + glm::vec3(baseRadius, height, baseRadius);
	return p;
}

float RTTexture::alpha(const glm::vec2 &uv) const {
	if (channels < 4 || width <= 0) return 1.0f;
	float x = uv.x - std::floor(uv.x), y = uv.y - std::floor(uv.y);		// the texture repeats
	int ix = std::min((int)(x * width), width - 1), iy = std::min((int)(y * height), height - 1);
	return pixels[((size_t)iy * width + ix) * 4 + 3] * (1.0f / 255.0f);
}

void RTMesh::finish() {
	bvh.build(prims);
	glm::vec3 lo(1e30f), hi(-1e30f);
	for (const RTPrim &p : prims) { lo = glm::min(lo, p.boundsMin); hi = glm::max(hi, p.boundsMax); }
	boundsMin = lo; boundsMax = hi;
}

RTPrim RTPrim::instance(const RTMesh *mesh, const glm::mat4 &modelToWorld, const glm::vec3 &albedo, float reflectivity) {
	RTPrim p;
	p.shape = RT_INSTANCE;
	p.mesh = mesh;
	p.worldToModel = glm::inverse(modelToWorld);
	p.albedo = albedo;
	p.reflectivity = reflectivity;
	glm::vec3 lo(1e30f), hi(-1e30f);
	for (int i = 0; i < 8; ++i) {									// the box of the mesh, carried to the world
		glm::vec3 corner((i & 1) ? mesh->boundsMax.x : mesh->boundsMin.x, (i & 2) ? mesh->boundsMax.y : mesh->boundsMin.y, (i & 4) ? mesh->boundsMax.z : mesh->boundsMin.z);
		glm::vec3 w = glm::vec3(modelToWorld * glm::vec4(corner, 1.0f));
		lo = glm::min(lo, w); hi = glm::max(hi, w);
	}
	p.boundsMin = lo; p.boundsMax = hi;
	return p;
}

RTPrim RTPrim::triangle(const glm::vec3 &a, const glm::vec3 &b, const glm::vec3 &c, const glm::vec3 &albedo) {
	RTPrim p;
	p.shape = RT_TRIANGLE;
	p.v0 = a; p.e1 = b - a; p.e2 = c - a;
	p.albedo = albedo;
	const glm::vec3 pad(1e-3f);							// a flat triangle has no thickness: give its box some, so the BVH test cannot miss it
	p.boundsMin = glm::min(a, glm::min(b, c)) - pad;
	p.boundsMax = glm::max(a, glm::max(b, c)) + pad;
	return p;
}

// Distance along the ray to the first hit, or 0 if it misses (like smallpt's Sphere::intersect)
float RTPrim::intersect(const RTRay &r, const RTPrim **inner, bool anyHit) const {
	const float eps = 1e-3f;
	if (shape == RT_INSTANCE) {
		// Move the ray into the mesh's space. The direction is not made unit length, so t means the same thing there
		// and in the world.
		RTRay local{ glm::vec3(worldToModel * glm::vec4(r.o, 1.0f)), glm::vec3(worldToModel * glm::vec4(r.d, 0.0f)) };
		RTHit h;
		float best = 1.0e9f;
		if (!mesh->bvh.intersect(mesh->prims, local, best, h, anyHit)) return 0.0f;
		if (inner) *inner = h.prim;
		return best;
	}
	if (shape == RT_TRIANGLE) {
		// Moller-Trumbore: solve O + t d = v0 + u e1 + v e2 for (t, u, v). The point is inside the triangle when
		// u >= 0, v >= 0 and u + v <= 1 (the barycentric coordinates are 1 - u - v, u and v: the lecture's a, b, c).
		glm::vec3 pvec = glm::cross(r.d, e2);
		float det = glm::dot(e1, pvec);
		if (std::fabs(det) < 1e-9f) return 0.0f;				// the ray is parallel to the triangle's plane
		float inv = 1.0f / det;
		glm::vec3 tvec = r.o - v0;
		float u = glm::dot(tvec, pvec) * inv;
		if (u < 0.0f || u > 1.0f) return 0.0f;
		glm::vec3 qvec = glm::cross(tvec, e1);
		float v = glm::dot(r.d, qvec) * inv;
		if (v < 0.0f || u + v > 1.0f) return 0.0f;
		float t = glm::dot(e2, qvec) * inv;
		if (t <= eps) return 0.0f;
		if (alphaTexture) {
			// A needle or a leaf: the triangle is only there where the texture is opaque
			glm::vec2 uv = (1.0f - u - v) * uv0 + u * uv1 + v * uv2;
			if (alphaTexture->alpha(uv) < alphaCutoff) return 0.0f;
		}
		return t;
	}
	if (shape == RT_ELLIPSOID) {
		// Move the ray into the ellipsoid's own space, where it is a unit sphere: smallpt's quadratic
		glm::vec3 inv = 1.0f / radii;
		glm::vec3 o = rtRotY(r.o - centre, -sinYaw, cosYaw) * inv;
		glm::vec3 d = rtRotY(r.d, -sinYaw, cosYaw) * inv;
		float a = glm::dot(d, d), b = glm::dot(o, d), c = glm::dot(o, o) - 1.0f;
		float det = b * b - a * c;
		if (det < 0.0f) return 0.0f;
		det = std::sqrt(det);
		float t = (-b - det) / a;
		if (t > eps) return t;
		t = (-b + det) / a;
		return (t > eps) ? t : 0.0f;
	}
	// Cone with its apex up: x^2 + z^2 = (k * (apexY - y))^2, limited to the height of the cone
	glm::vec3 o = r.o - (centre + glm::vec3(0.0f, height, 0.0f));		// relative to the apex
	const glm::vec3 &d = r.d;
	float k2 = k * k;
	float a = d.x * d.x + d.z * d.z - k2 * d.y * d.y;
	float b = o.x * d.x + o.z * d.z - k2 * o.y * d.y;
	float c = o.x * o.x + o.z * o.z - k2 * o.y * o.y;
	if (std::fabs(a) < 1e-9f) return 0.0f;
	float det = b * b - a * c;
	if (det < 0.0f) return 0.0f;
	det = std::sqrt(det);
	float t1 = (-b - det) / a, t2 = (-b + det) / a;
	if (t1 > t2) std::swap(t1, t2);
	for (float t : { t1, t2 }) {
		if (t <= eps) continue;
		float y = o.y + t * d.y;										// below the apex: -height..0 is the cone
		if (y >= -height && y <= 0.0f) return t;
	}
	return 0.0f;
}

glm::vec3 RTPrim::normalAt(const glm::vec3 &p, const RTPrim *inner) const {
	if (shape == RT_INSTANCE) {
		// The normal of the triangle (in the mesh's space) goes back to the world with the inverse transpose
		glm::vec3 n = inner ? inner->normalAt(p) : glm::vec3(0.0f, 1.0f, 0.0f);
		return glm::normalize(glm::transpose(glm::mat3(worldToModel)) * n);
	}
	if (shape == RT_TRIANGLE) {
		glm::vec3 n = glm::cross(e1, e2);
		float len = glm::length(n);
		return (len > 1e-12f) ? n / len : glm::vec3(0.0f, 1.0f, 0.0f);			// a degenerate triangle must not make a NaN
	}
	if (shape == RT_ELLIPSOID) {
		glm::vec3 inv = 1.0f / radii;
		glm::vec3 q = rtRotY(p - centre, -sinYaw, cosYaw) * inv * inv;		// gradient of the ellipsoid's equation
		return glm::normalize(rtRotY(q, sinYaw, cosYaw));
	}
	glm::vec3 q = p - (centre + glm::vec3(0.0f, height, 0.0f));
	return glm::normalize(glm::vec3(q.x, -k * k * q.y, q.z));
}

// ---------------------------------------------------------------------------
// BVH. Leaves hold up to 4 shapes.
// ---------------------------------------------------------------------------
void BVH::build(const std::vector<RTPrim> &prims) {
	nodes.clear();
	order.resize(prims.size());
	for (size_t i = 0; i < prims.size(); ++i) order[i] = (int)i;
	if (!prims.empty()) buildNode(prims, 0, (int)prims.size());
}

int BVH::buildNode(const std::vector<RTPrim> &prims, int begin, int end) {
	int index = (int)nodes.size();
	nodes.emplace_back();
	glm::vec3 lo(1e30f), hi(-1e30f), clo(1e30f), chi(-1e30f);
	for (int i = begin; i < end; ++i) {
		const RTPrim &p = prims[order[i]];
		lo = glm::min(lo, p.boundsMin); hi = glm::max(hi, p.boundsMax);
		glm::vec3 c = 0.5f * (p.boundsMin + p.boundsMax);
		clo = glm::min(clo, c); chi = glm::max(chi, c);
	}
	nodes[index].bmin = lo; nodes[index].bmax = hi;

	if (end - begin <= 4) {
		nodes[index].first = begin; nodes[index].count = end - begin;
		return index;
	}
	// Split at the median along the axis where the centres are most spread out
	glm::vec3 ext = chi - clo;
	int axis = (ext.x > ext.y && ext.x > ext.z) ? 0 : (ext.y > ext.z ? 1 : 2);
	int mid = (begin + end) / 2;
	std::nth_element(order.begin() + begin, order.begin() + mid, order.begin() + end, [&](int a, int b) {
		return (prims[a].boundsMin[axis] + prims[a].boundsMax[axis]) < (prims[b].boundsMin[axis] + prims[b].boundsMax[axis]);
	});
	int l = buildNode(prims, begin, mid);
	int r = buildNode(prims, mid, end);
	nodes[index].left = l; nodes[index].right = r;
	return index;
}

static bool hitBox(const glm::vec3 &bmin, const glm::vec3 &bmax, const RTRay &r, const glm::vec3 &invD, float tMax) {
	glm::vec3 t0 = (bmin - r.o) * invD, t1 = (bmax - r.o) * invD;
	glm::vec3 lo = glm::min(t0, t1), hi = glm::max(t0, t1);
	float tNear = std::max(std::max(lo.x, lo.y), std::max(lo.z, 0.0f));
	float tFar = std::min(std::min(hi.x, hi.y), std::min(hi.z, tMax));
	return tNear <= tFar;
}

bool BVH::intersect(const std::vector<RTPrim> &prims, const RTRay &r, float &best, RTHit &hit, bool anyHit) const {
	if (nodes.empty()) return false;
	glm::vec3 invD = 1.0f / r.d;
	int stack[64];
	int top = 0;
	stack[top++] = 0;
	bool found = false;
	while (top > 0) {
		const Node &n = nodes[stack[--top]];
		if (!hitBox(n.bmin, n.bmax, r, invD, best)) continue;
		if (n.count > 0) {
			for (int i = n.first; i < n.first + n.count; ++i) {
				const RTPrim &p = prims[order[i]];
				if (p.shadowOnly && !anyHit) continue;
				const RTPrim *inner = nullptr;
				float t = p.intersect(r, &inner, anyHit);
				if (t > 0.0f && t < best) {
					best = t; hit.t = t; hit.prim = &p; hit.inner = inner; found = true;
					if (anyHit) return true;
				}
			}
		} else {
			stack[top++] = n.left;
			stack[top++] = n.right;
		}
	}
	return found;
}

// ---------------------------------------------------------------------------
// Sky
// ---------------------------------------------------------------------------
glm::vec3 RTSky::sample(const glm::vec3 &d) const {
	glm::vec3 a = glm::abs(d);
	int face;
	if (a.x >= a.y && a.x >= a.z) face = d.x > 0.0f ? 3 : 2;
	else if (a.y >= a.z)          face = d.y > 0.0f ? 4 : 5;
	else                          face = d.z > 0.0f ? 0 : 1;
	float major = std::max(a.x, std::max(a.y, a.z));
	glm::vec3 p = d / major;												// the point where the ray leaves the unit cube

	const float *v = &cubeVertices[face * 12];
	const float *uv = &cubeUVs[face * 8];
	glm::vec3 v0(v[0], v[1], v[2]), v1(v[3], v[4], v[5]), v3(v[9], v[10], v[11]);
	float s = glm::dot(p - v0, v1 - v0) / 4.0f;							// the face is 2 x 2: how far along each edge
	float t = glm::dot(p - v0, v3 - v0) / 4.0f;
	float u = uv[0] + s * (uv[2] - uv[0]) + t * (uv[6] - uv[0]);
	float w = uv[1] + s * (uv[3] - uv[1]) + t * (uv[7] - uv[1]);
	int x = glm::clamp((int)(u * width), 0, width - 1);
	int y = glm::clamp((int)(w * height), 0, height - 1);
	const unsigned char *px = &pixels[3 * ((size_t)y * width + x)];
	return glm::vec3(px[0], px[1], px[2]) * (1.0f / 255.0f);
}

// ---------------------------------------------------------------------------
// Tracing
// ---------------------------------------------------------------------------
static glm::vec3 rtToHDR(const glm::vec3 &display) {						// same as toHDR() in the shaders
	glm::vec3 l = glm::min(glm::pow(display, glm::vec3(2.2f)), glm::vec3(0.95f));
	return l / (glm::vec3(1.0f) - l);
}

static float rtRand(uint32_t &state) {										// xorshift32: a random number in [0, 1)
	state ^= state << 13; state ^= state >> 17; state ^= state << 5;
	return (state >> 8) * (1.0f / 16777216.0f);
}

// Same fog as the shaders, for a point 'dist' away (along the ray) at height y
static glm::vec3 rtFog(const RTFrame &f, const glm::vec3 &colour, float dist, float y) {
	float t = glm::clamp((dist - f.fogStart) / (f.fogEnd - f.fogStart), 0.0f, 1.0f);
	float s = t * t * (3.0f - 2.0f * t);
	float mist = f.mistAmount * std::exp(-std::max(y, 0.0f) * f.mistFalloff) * glm::clamp(dist / f.fogEnd, 0.0f, 1.0f);
	return glm::mix(colour, rtToHDR(f.fogColor), glm::clamp(std::max(s, mist), 0.0f, 1.0f));
}

// smallpt's intersect(): the closest shape along a ray (the BVH for the static ones, a plain loop for the stags)
static bool rtIntersect(const RTFrame &f, const RTRay &r, float tMax, RTHit &hit, bool anyHit) {
	float best = tMax;
	bool found = f.scene->bvh.intersect(f.scene->prims, r, best, hit, anyHit);
	if (found && anyHit) return true;
	for (const RTPrim &p : f.dynamicPrims) {
		if (p.shadowOnly && !anyHit) continue;
		const RTPrim *inner = nullptr;
		float t = p.intersect(r, &inner, anyHit);
		if (t > 0.0f && t < best) {
			best = t; hit.t = t; hit.prim = &p; hit.inner = inner; found = true;
			if (anyHit) return true;
		}
	}
	return found;
}

// Fraction of the moon that can be seen from p: shoot grid x grid rays to random points on the moon's disc
// (one random point in each cell of the grid, so they are spread evenly) and count how many get through.
static float rtSoftShadow(const RTFrame &f, const glm::vec3 &p, int grid, uint32_t &rng) {
	glm::vec3 L = f.lightDir;
	glm::vec3 T = glm::normalize(glm::cross(L, std::fabs(L.y) < 0.9f ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0)));
	glm::vec3 B = glm::cross(L, T);
	int lit = 0;
	for (int i = 0; i < grid; ++i) {
		for (int j = 0; j < grid; ++j) {
			float u = (i + rtRand(rng)) / grid, v = (j + rtRand(rng)) / grid;
			float radius = kMoonAngularRadius * std::sqrt(u);
			float angle = glm::two_pi<float>() * v;
			glm::vec3 dir = glm::normalize(L + radius * (std::cos(angle) * T + std::sin(angle) * B));
			RTHit hit;
			if (!rtIntersect(f, { p, dir }, 1.0e9f, hit, true)) ++lit;
		}
	}
	return (float)lit / (float)(grid * grid);
}

// The lantern point lights, the same formula as lanternLight() in the shaders
static glm::vec3 rtLanternLight(const RTFrame &f, const glm::vec3 &N, const glm::vec3 &p) {
	glm::vec3 sum(0.0f);
	for (const glm::vec3 &l : f.lanterns) {
		glm::vec3 toLight = l - p;
		float d2 = glm::dot(toLight, toLight);
		float ndl = std::max(glm::dot(N, toLight * (1.0f / std::sqrt(d2 + 1e-4f))), 0.0f);
		float falloff = 1.0f / (1.0f + d2 / (f.lanternSoftness * f.lanternSoftness));
		float window = glm::clamp(1.0f - d2 / (f.lanternRange * f.lanternRange), 0.0f, 1.0f);
		sum += f.lanternColour * ndl * falloff * window * window;
	}
	return sum;
}

// The lecture's trace() + shade(), in smallpt's radiance() form: the colour (linear HDR) that comes back along a ray.
//   trace: find the closest thing the ray hits (the shapes, or the ground plane: t = (d - n.O) / (n.d) with n = up)
//   shade: nothing hit -> the sky. A lantern -> its glow. Otherwise the local light (ambient, the moon with a soft
//          shadow, the lanterns) and, if the surface is not diffuse, + rho_refl * shade(reflected ray), recursing
//          until the depth limit or until the ray's weight (the product of the rho's so far) is too small.
// The fog is applied for the distance travelled along this ray.
static glm::vec3 rtRadiance(const RTFrame &f, const RTRay &r, uint32_t &rng, int depth, float weight) {
	RTHit hit;
	float tPrim = 1.0e9f;
	bool hitPrim = rtIntersect(f, r, 1.0e9f, hit, false);
	if (hitPrim) tPrim = hit.t;
	float tGround = (r.d.y < 0.0f) ? (kRTGroundY - r.o.y) / r.d.y : 1.0e9f;

	if (!hitPrim && tGround >= 1.0e9f) {
		// Nothing hit: the sky, blended into the fog at the horizon exactly like box.frag
		glm::vec3 sky = rtSky.loaded() ? rtSky.sample(r.d) : f.fogColor * 1.5f;
		float h = glm::smoothstep(0.0f, 0.3f, r.d.y);
		return rtToHDR(glm::mix(f.fogColor, sky, h));
	}

	glm::vec3 albedo, N, emission(0.0f);
	float t, rho = 0.0f;
	if (hitPrim && tPrim < tGround) {
		t = tPrim;
		albedo = hit.prim->albedo;
		emission = hit.prim->emission;
		rho = hit.prim->reflectivity;
		N = hit.prim->normalAt(r.o + t * r.d, hit.inner);
		if (glm::dot(N, r.d) > 0.0f) N = -N;
	} else {
		t = tGround;
		albedo = rtGroundAlbedo;
		N = glm::vec3(0.0f, 1.0f, 0.0f);
	}
	glm::vec3 p = r.o + t * r.d;

	glm::vec3 colour;
	if (emission.x + emission.y + emission.z > 0.0f) {
		colour = emission;
	} else {
		float ndl = std::max(glm::dot(N, f.lightDir), 0.0f);
		float vis = (ndl > 0.0f) ? rtSoftShadow(f, p + N * 0.05f, kRTReflectionShadowGrid, rng) : 0.0f;
		colour = albedo * (kRTAmbient + f.lightIntensity * ndl * vis + rtLanternLight(f, N, p));
		if (rho > 0.0f && depth < kRTMaxDepth && weight * rho > kRTMinWeight) {
			// Not diffuse: Whitted's reflected ray, I - 2 (I.N) N, and recurse
			glm::vec3 R = r.d - 2.0f * glm::dot(r.d, N) * N;
			colour += rho * rtRadiance(f, { p + N * 0.05f, R }, rng, depth + 1, weight * rho);
		}
	}
	return rtFog(f, colour, t, p.y);
}

// One row of the image. The camera rays come from the G-buffer: it says what each pixel sees (sky, a surface or
// water) and where, so only the pixels that need ray tracing cost anything.
static void rtTraceRow(const RTFrame &f, int y, float *reflection, float *shadow) {
	for (int x = 0; x < f.width; ++x) {
		size_t i = (size_t)y * f.width + x;
		float *refl = &reflection[4 * i];
		float *shad = &shadow[4 * i];
		refl[0] = refl[1] = refl[2] = refl[3] = 0.0f;
		shad[0] = shad[1] = shad[2] = shad[3] = 0.0f;

		const glm::vec4 &g = f.gPosition[i];
		if (g.w < 0.5f) continue;										// sky: nothing to trace

		glm::vec3 p = glm::vec3(f.invView * glm::vec4(glm::vec3(g), 1.0f));		// the visible point, in the world

		// The random numbers come from the world position (rounded to 4 units), not from the pixel number. The noise
		// then stays glued to the ground when the camera moves, instead of swimming over the screen.
		uint32_t rng = (uint32_t)((int)std::floor(p.x * 0.25f) * 73856093) ^ (uint32_t)((int)std::floor(p.z * 0.25f) * 19349663) ^ 0x9E3779B9u;
		if (rng == 0) rng = 1;

		if (g.w > 1.5f) {
			// Water. The camera ray is the line from the eye to this point. The water is flat, so its normal is
			// straight up. Mirror (RTIOW's metal::scatter): r = v - 2 (v.n) n, then ask rtRadiance() what it sees.
			glm::vec3 v = glm::normalize(p - f.eye);
			glm::vec3 N(0.0f, 1.0f, 0.0f);
			glm::vec3 R = v - 2.0f * glm::dot(v, N) * N;
			// The water fades out towards its rim (pond.frag), so the ground can be seen through it there. That ground
			// pixel looks up its shadow at the point where this same camera ray reaches the ground, so work out the
			// soft shadow for that point too. gbuffer_pond.frag puts how far out the point is (0 centre, 1 rim) in the
			// normal's w. It is only needed in the outer part, where the water is see-through.
			if (f.gNormal[i].w > kRTWaterRimStart && v.y < -0.001f) {
				float tGround = (kRTGroundY - f.eye.y) / v.y;
				glm::vec3 below = f.eye + v * tGround;			// the ground point behind the water
				float belowDist = glm::length(below - f.eye);
				if (belowDist < f.maxDistance) {
					shad[0] = rtSoftShadow(f, below + glm::vec3(0.0f, 0.05f, 0.0f), kRTShadowGrid, rng);
					shad[1] = 1.0f; shad[2] = belowDist;
				}
			}
			glm::vec3 c = rtRadiance(f, { p + N * 0.05f, R }, rng, 1, 1.0f);
			if (!(std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z))) continue;		// never let a NaN into the texture: it would spread through the bloom
			c = glm::min(c, glm::vec3(50.0f));
			refl[0] = c.x; refl[1] = c.y; refl[2] = c.z; refl[3] = 1.0f;
			continue;
		}

		// A surface. Soft shadows are only worked out for the ground: the stand-in shapes are not the real meshes,
		// so a tree's own surface would be inside its stand-in and shadow itself.
		glm::vec3 n = glm::normalize(glm::mat3(f.invView) * glm::vec3(f.gNormal[i]));
		float dist = glm::length(p - f.eye);
		if (n.y > 0.98f && std::fabs(p.y - kRTGroundY) < 0.2f && dist < f.maxDistance) {
			float vis = rtSoftShadow(f, p + glm::vec3(0.0f, 0.05f, 0.0f), kRTShadowGrid, rng);
			shad[0] = vis; shad[1] = 1.0f; shad[2] = dist;
		}
	}
}

// The shadow image is sampled with linear filtering, so a ground pixel next to something that is not ground (the edge
// of a pond, the foot of a tree) blends in texels with no shadow data. Their coverage drops below 0.5 and the shader
// falls back to the hard shadow map there. To prevent that, every texel without data that touches texels with data
// copies their average (alpha = 1 marks it as filled in). Done twice, so the data reaches two texels out.
static const int kRTShadowFillPasses = 2;

static void rtFillShadowEdges(int width, int height, float *shadow) {
	std::vector<float> source;
	for (int pass = 0; pass < kRTShadowFillPasses; ++pass) {
		source.assign(shadow, shadow + (size_t)width * height * 4);		// read from this copy, so one pass only grows by one texel
		for (int y = 0; y < height; ++y) {
			for (int x = 0; x < width; ++x) {
				size_t i = (size_t)y * width + x;
				if (source[4 * i + 1] > 0.5f) continue;					// already has data
				float vis = 0.0f, dist = 0.0f;
				int count = 0;
				for (int dy = -1; dy <= 1; ++dy) {
					for (int dx = -1; dx <= 1; ++dx) {
						int nx = x + dx, ny = y + dy;
						if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
						size_t j = (size_t)ny * width + nx;
						if (source[4 * j + 1] > 0.5f) { vis += source[4 * j]; dist += source[4 * j + 2]; ++count; }
					}
				}
				if (count == 0) continue;
				shadow[4 * i] = vis / count;
				shadow[4 * i + 1] = 1.0f;
				shadow[4 * i + 2] = dist / count;
				shadow[4 * i + 3] = 1.0f;
			}
		}
	}
}

// ---------------------------------------------------------------------------
// Worker threads
// ---------------------------------------------------------------------------
void RayTracer::start(unsigned threadCount) {
	for (unsigned i = 0; i < threadCount; ++i)
		workers.emplace_back([this] { workerLoop(); });
}

void RayTracer::startJob(RTFrame &&job) {
	frame = std::move(job);
	reflection.assign((size_t)frame.width * frame.height * 4, 0.0f);
	shadow.assign((size_t)frame.width * frame.height * 4, 0.0f);
	nextRow = 0;
	workersBusy = (int)workers.size();
	finished.store(false, std::memory_order_relaxed);
	{
		std::lock_guard<std::mutex> lock(mutex);
		++jobId;
	}
	wake.notify_all();
}

void RayTracer::workerLoop() {
	unsigned seen = 0;
	for (;;) {
		{
			std::unique_lock<std::mutex> lock(mutex);
			wake.wait(lock, [&] { return quit || jobId != seen; });
			if (quit) return;
			seen = jobId;
		}
		int y;
		while ((y = nextRow.fetch_add(1)) < frame.height)		// smallpt's "schedule(dynamic, 1)": one row at a time
			rtTraceRow(frame, y, reflection.data(), shadow.data());
		if (workersBusy.fetch_sub(1) == 1) {					// the last one to finish
			rtFillShadowEdges(frame.width, frame.height, shadow.data());	// every row is done, so this needs no lock
			finished.store(true, std::memory_order_release);
		}
	}
}

RayTracer::~RayTracer() {
	{
		std::lock_guard<std::mutex> lock(mutex);
		quit = true;
	}
	wake.notify_all();
	for (std::thread &t : workers) t.join();
}