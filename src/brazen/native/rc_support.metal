// Convex objects of the native CCD: float32 twin of brazen/collision/ccdobj.py, ported from
// MuJoCo 4.0.1 src/engine/engine_collision_convex.c (mjc_initCCDObj, support functions) and
// engine_collision_gjk.c (support, gjkSupport, epaSupport). Copyright 2021 DeepMind
// Technologies Limited, Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0);
// modified: float32, Metal.
#define G_PLANE 0
#define G_HFIELD 1     // one heightfield prism (rc_hfield.metal): pos its centre, rot rows its top vertices, size.x the base z
#define G_SPHERE 2
#define G_CAPSULE 3
#define G_CYLINDER 5
#define G_BOX 6
#define G_MESH 7
#define SHRINK_NONE 0
#define SHRINK_POINT 1     // a sphere in mjc_ccd's shallow pass
#define SHRINK_LINE 2      // a capsule in mjc_ccd's shallow pass

// MuJoCo's compiled mesh tables (mesh_vert, mesh_graph, mesh_poly*), shared by all envs.
struct Meshes {
    const device float *vert;        // 3 per vertex, geom frame
    const device int *vertadr;       // per mesh
    const device int *vertnum;
    const device int *graphadr;      // -1 without graph
    const device int *graph;
    const device int *polyadr;       // per mesh
    const device float *polynormal;  // 3 per polygon
    const device int *polyvertadr;   // per polygon (global)
    const device int *polyvertnum;
    const device int *polyvert;      // local vertex ids
    const device int *polymapadr;    // per global vertex
    const device int *polymapnum;
    const device int *polymap;       // local polygon ids
};

struct Geom {
    int type;
    int mesh;          // mesh id or -1
    float3 pos;
    Rot rot;
    float3 size;
    float rbound;      // bounding-sphere radius (MuJoCo geom_rbound)
    float margin;
    int vertindex;     // last support vertex (box corner bits / mesh vertex), exhaustive warm start
    int meshindex;     // hill-climb warm start (graph-local id)
    int shrink;
};

inline void ccd_reset(thread Geom &g, float margin) { g.margin = margin; g.vertindex = -1; g.meshindex = -1; g.shrink = SHRINK_NONE; }

inline float3 mesh_vert(thread const Meshes &M, int mesh, int i) {
    const device float *v = M.vert + 3 * (M.vertadr[mesh] + i);
    return float3(v[0], v[1], v[2]);
}

inline bool hillclimbs(thread const Meshes &M, thread const Geom &g) {
    return M.graphadr[g.mesh] >= 0 && M.vertnum[g.mesh] >= 10;
}

inline float3 mesh_support(thread const Meshes &M, thread Geom &g, float3 ld) {
    if (!hillclimbs(M, g)) {
        int n = M.vertnum[g.mesh], imax = 0;
        float best = -3.40282347e38f;
        if (g.vertindex >= 0) { imax = g.vertindex; best = dot(ld, mesh_vert(M, g.mesh, imax)); }
        for (int i = 0; i < n; ++i) {
            float d = dot(ld, mesh_vert(M, g.mesh, i));
            if (d > best) { best = d; imax = i; }
        }
        g.vertindex = imax;
        return mesh_vert(M, g.mesh, imax);
    }
    const device int *G = M.graph + M.graphadr[g.mesh];   // the 27 hill-climb seeds sit just before it (native.py)
    int numvert = G[0];
    int cx = int(ld.x > 0.4f) - int(ld.x < -0.4f) + 1, cy = int(ld.y > 0.4f) - int(ld.y < -0.4f) + 1;
    int cz = int(ld.z > 0.4f) - int(ld.z < -0.4f) + 1;
    int seed = G[-27 + cx * 9 + cy * 3 + cz], imax = seed, prev = -1;
    if (g.meshindex >= 0 && !(dot(ld, mesh_vert(M, g.mesh, G[2 + numvert + seed])) >
                              dot(ld, mesh_vert(M, g.mesh, G[2 + numvert + g.meshindex])))) imax = g.meshindex;
    float best = dot(ld, mesh_vert(M, g.mesh, G[2 + numvert + imax]));
    while (imax != prev) {
        prev = imax;
        for (int i = G[2 + imax]; G[2 + 2 * numvert + i] >= 0; ++i) {
            int sub = G[2 + 2 * numvert + i];
            float d = dot(ld, mesh_vert(M, g.mesh, G[2 + numvert + sub]));
            if (d > best) { best = d; imax = sub; }
        }
    }
    g.meshindex = imax;
    g.vertindex = G[2 + numvert + imax];
    return mesh_vert(M, g.mesh, g.vertindex);
}

// obj->support: point of g along the unit world direction d (no margin).
inline float3 geom_support(thread const Meshes &M, thread Geom &g, float3 d) {
    if (g.type == G_HFIELD) {   // mjc_prism_support: best vertex of the bottom (d.z < 0) or top triangle
        float3 v[3] = {g.rot.r0, g.rot.r1, g.rot.r2};
        if (d.z < 0.0f) for (int i = 0; i < 3; ++i) v[i].z = g.size.x;
        int best = 0;
        float bd = dot(v[0], d);
        for (int i = 1; i < 3; ++i) { float t = dot(v[i], d); if (t > bd) { bd = t; best = i; } }
        return v[best];
    }
    if (g.shrink == SHRINK_POINT) return g.pos;
    if (g.shrink == SHRINK_LINE) return rcol(g.rot, 2) * (dot(rcol(g.rot, 2), d) >= 0.0f ? g.size.y : -g.size.y) + g.pos;
    if (g.type == G_SPHERE) return d * g.size.x + g.pos;
    float3 ld = rtmul(g.rot, d), loc;
    if (g.type == G_CAPSULE) {
        loc = ld * g.size.x;
        loc.z += ld.z >= 0.0f ? g.size.y : -g.size.y;
    } else if (g.type == G_CYLINDER) {
        float n2 = ld.x * ld.x + ld.y * ld.y;
        float scl = n2 >= RC_MINVAL * RC_MINVAL ? g.size.x / sqrt(n2) : 0.0f;
        loc = float3(scl * ld.x, scl * ld.y, ld.z >= 0.0f ? g.size.y : -g.size.y);
        g.vertindex = ld.z >= 0.0f ? 0 : 1;   // the cap (MuJoCo 4: multi-contact reads it)
    } else if (g.type == G_BOX) {
        loc = float3(ld.x >= 0.0f ? g.size.x : -g.size.x, ld.y >= 0.0f ? g.size.y : -g.size.y, ld.z >= 0.0f ? g.size.z : -g.size.z);
        g.vertindex = (loc.x > 0.0f ? 1 : 0) | (loc.y > 0.0f ? 2 : 0) | (loc.z > 0.0f ? 4 : 0);
    } else {
        loc = mesh_support(M, g, ld);
    }
    return rmul(g.rot, loc) + g.pos;
}

struct Vertex { float3 vert, vert1, vert2; int index1, index2; };

// Minkowski support S_1(d) - S_2(-d), each geom inflated by half its margin.
inline Vertex ccd_support(thread const Meshes &M, thread Geom &g1, thread Geom &g2, float3 d, float3 dneg) {
    Vertex v;
    v.vert1 = geom_support(M, g1, d);
    if (g1.margin > 0.0f) v.vert1 = v.vert1 + d * (0.5f * g1.margin);
    v.vert2 = geom_support(M, g2, dneg);
    if (g2.margin > 0.0f) v.vert2 = v.vert2 + dneg * (0.5f * g2.margin);
    v.vert = v.vert1 - v.vert2;
    v.index1 = g1.vertindex; v.index2 = g2.vertindex;
    return v;
}

inline Vertex epa_support(thread const Meshes &M, thread Geom &g1, thread Geom &g2, float3 d, float dnorm) {
    float3 dir = float3(1.0f, 0.0f, 0.0f), dneg = float3(-1.0f, 0.0f, 0.0f);
    if (dnorm > RC_MINVAL) { dir = d / dnorm; dneg = -dir; }
    return ccd_support(M, g1, g2, dir, dneg);
}
