// BW-MIS-PRISM: Clean-Room Native C++20/OpenMP Maximum Independent Set & Minimum Vertex Cover Solver
// Author: Theo Coleman (BespokeWorks AI Ltd, Birmingham, United Kingdom)
// License: CC-BY-4.0
//
// Core Algorithmic Architecture (strictly blind to BKS targets):
//   1. Exact Graph Kernelization Engine (iterated to fixed point with exact unfolding stack):
//      - Degree-0 (isolated) & Degree-1 (pendant) exact inclusion
//      - Degree-2 Simplicial Triangle inclusion & Degree-2 Non-Edge Vertex Folding
//      - Exact Neighborhood Dominance elimination (N[v] subset N[u])
//      - Exact Degree-3 Twin reduction (clique-edge inclusion & independent-neighborhood folding)
//      - Exact Unconfined Vertex elimination (Xiao-Nagamochi)
//      - Exact Nemhauser-Trotter LP Half-Integrality Persistence via Hopcroft-Karp & Konig MVC
//   2. Dynamic-Weight (1,2)-Swap & (2,3)-Swap Local Search:
//      - O(1) XOR-sum unique-blocker tracking for tightness-1 vertices
//      - Multi-vertex freed-neighborhood greedy insertion ((1,k) and (2,k) swaps)
//      - Vertex frequency penalties & adaptive forced-insertion plateau walks
//   3. Evolutionary Separator-Guided Recombination:
//      - Randomized BFS + boundary-minimizing label-propagation vertex separator (L, R)
//      - Exact Konig / Hopcroft-Karp Optimal Bipartite Splice Crossover on (A cap L) U (B cap R)
//      - Cooperative OpenMP elite population with diversity maintenance

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bwmis {

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed = 0x9e3779b97f4a7c15ULL)
        : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next_u64() {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return s = x;
    }
    inline int next_int(int n) {
        return static_cast<int>(next_u64() % static_cast<uint64_t>(n));
    }
    inline double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct GraphCSR {
    int N = 0;
    int64_t M = 0;
    std::vector<int> row_ptr;
    std::vector<int> col_idx;

    bool load_metis(const std::string& path) {
        std::ifstream in(path);
        if (!in) return false;
        std::string line;
        int n_hdr = 0;
        int64_t m_hdr = 0;
        while (std::getline(in, line)) {
            size_t p = line.find_first_not_of(" \t\r\n");
            if (p == std::string::npos || line[p] == '%') continue;
            std::istringstream iss(line);
            if (!(iss >> n_hdr >> m_hdr)) return false;
            break;
        }
        if (n_hdr <= 0) return false;
        N = n_hdr;
        row_ptr.assign(N + 1, 0);
        col_idx.clear();
        col_idx.reserve(static_cast<size_t>(m_hdr) * 2);

        int v_read = 0;
        while (v_read < N && std::getline(in, line)) {
            size_t p = line.find_first_not_of(" \t\r\n");
            if (p != std::string::npos && line[p] == '%') continue;
            row_ptr[v_read] = static_cast<int>(col_idx.size());
            if (p != std::string::npos) {
                const char* ptr = line.c_str() + p;
                while (*ptr) {
                    while (*ptr == ' ' || *ptr == '\t' || *ptr == '\r' || *ptr == '\n') ++ptr;
                    if (!*ptr) break;
                    int nb = 0;
                    while (*ptr >= '0' && *ptr <= '9') {
                        nb = nb * 10 + (*ptr - '0');
                        ++ptr;
                    }
                    if (nb >= 1 && nb <= N && nb - 1 != v_read) {
                        col_idx.push_back(nb - 1);
                    }
                }
            }
            ++v_read;
        }
        row_ptr[N] = static_cast<int>(col_idx.size());
        M = static_cast<int64_t>(col_idx.size()) / 2;
        return v_read == N;
    }

    bool verify_is(const std::vector<uint8_t>& in_set, int& out_size) const {
        if (static_cast<int>(in_set.size()) < N) return false;
        int cnt = 0;
        for (int u = 0; u < N; ++u) {
            if (!in_set[u]) continue;
            ++cnt;
            for (int e = row_ptr[u]; e < row_ptr[u + 1]; ++e) {
                int v = col_idx[e];
                if (in_set[v]) return false;
            }
        }
        out_size = cnt;
        return true;
    }
};

// ============================================================================
// Exact Hopcroft-Karp Maximum Bipartite Matching + Konig MVC
// ============================================================================
struct BipartiteHK {
    int nL = 0;
    int nR = 0;
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
    std::vector<int> matchL;
    std::vector<int> matchR;
    std::vector<int> dist;
    std::vector<int> cur_edge;
    std::vector<int> q;

    int max_matching() {
        matchL.assign(nL, -1);
        matchR.assign(nR, -1);
        dist.assign(nL, -1);
        cur_edge.assign(nL, 0);
        q.resize(nL);

        // Greedy initial matching for instant warm start
        int matching = 0;
        for (int u = 0; u < nL; ++u) {
            for (int e = row_ptr[u]; e < row_ptr[u + 1]; ++e) {
                int v = col_idx[e];
                if (matchR[v] == -1) {
                    matchL[u] = v;
                    matchR[v] = u;
                    ++matching;
                    break;
                }
            }
        }

        // Iterative DFS stack for Hopcroft-Karp (zero recursion stack overflow on 300k+ graphs!)
        std::vector<int> st_u;
        std::vector<int> st_v;
        st_u.reserve(1024);
        st_v.reserve(1024);

        while (true) {
            int qh = 0, qt = 0;
            for (int u = 0; u < nL; ++u) {
                if (matchL[u] == -1) {
                    dist[u] = 0;
                    q[qt++] = u;
                } else {
                    dist[u] = -1;
                }
            }
            bool found_aug = false;
            while (qh < qt) {
                int u = q[qh++];
                int du = dist[u];
                for (int e = row_ptr[u]; e < row_ptr[u + 1]; ++e) {
                    int v = col_idx[e];
                    int mu = matchR[v];
                    if (mu == -1) {
                        found_aug = true;
                    } else if (dist[mu] == -1) {
                        dist[mu] = du + 1;
                        q[qt++] = mu;
                    }
                }
            }
            if (!found_aug) break;

            for (int u = 0; u < nL; ++u) cur_edge[u] = row_ptr[u];

            for (int start = 0; start < nL; ++start) {
                if (matchL[start] != -1) continue;
                st_u.clear();
                st_v.clear();
                st_u.push_back(start);
                while (!st_u.empty()) {
                    int u = st_u.back();
                    int& e = cur_edge[u];
                    int end_e = row_ptr[u + 1];
                    bool pushed = false;
                    while (e < end_e) {
                        int v = col_idx[e++];
                        int mu = matchR[v];
                        if (mu == -1) {
                            // Augment along path
                            matchL[u] = v;
                            matchR[v] = u;
                            for (int idx = static_cast<int>(st_v.size()) - 1; idx >= 0; --idx) {
                                int pu = st_u[idx];
                                int pv = st_v[idx];
                                matchL[pu] = pv;
                                matchR[pv] = pu;
                            }
                            ++matching;
                            st_u.clear();
                            st_v.clear();
                            pushed = true;
                            break;
                        } else if (dist[mu] == dist[u] + 1) {
                            st_v.push_back(v);
                            st_u.push_back(mu);
                            pushed = true;
                            break;
                        }
                    }
                    if (!pushed && !st_u.empty()) {
                        dist[u] = -1;
                        st_u.pop_back();
                        if (!st_v.empty()) st_v.pop_back();
                    }
                }
            }
        }
        return matching;
    }

    // Konig alternating reachability from unmatched L vertices:
    // Exact Min Vertex Cover = {u in L : !visL[u]} U {v in R : visR[v]}
    // Exact Max Independent Set = {u in L : visL[u]} U {v in R : !visR[v]}
    void konig_reachability(std::vector<uint8_t>& visL, std::vector<uint8_t>& visR) const {
        visL.assign(nL, 0);
        visR.assign(nR, 0);
        std::vector<int> bfs;
        bfs.reserve(nL);
        for (int u = 0; u < nL; ++u) {
            if (matchL[u] == -1) {
                visL[u] = 1;
                bfs.push_back(u);
            }
        }
        size_t head = 0;
        while (head < bfs.size()) {
            int u = bfs[head++];
            for (int e = row_ptr[u]; e < row_ptr[u + 1]; ++e) {
                int v = col_idx[e];
                if (!visR[v]) {
                    visR[v] = 1;
                    int mu = matchR[v];
                    if (mu != -1 && !visL[mu]) {
                        visL[mu] = 1;
                        bfs.push_back(mu);
                    }
                }
            }
        }
    }
};

// ============================================================================
// Exact Graph Kernelization Engine (with 100% Exact Reverse Unfolding Stack)
// ============================================================================
enum FoldType : uint8_t {
    OP_INCLUDE = 0,     // always include v
    OP_FOLD2 = 1,       // z folded from (v, u, w): z in I => u,w in I; z not in I => v in I
    OP_FOLD_TWIN3 = 2   // z folded from (u, v; a, b, c): z in I => a,b,c in I; z not in I => u,v in I
};

struct FoldOp {
    FoldType type;
    int z = -1;
    int v = -1;
    int u = -1;
    int w = -1;
    int a = -1;
    int b = -1;
    int c = -1;
};

struct KernelResult {
    GraphCSR kernel;
    std::vector<int> kernel_to_dyn;   // kernel vertex -> dynamic vertex ID
    int total_dyn_verts = 0;
    int orig_n = 0;
    int fixed_offset = 0;             // guaranteed exact IS size added by unfolding
    std::vector<FoldOp> ops;

    // Exact reduction diagnostics
    int deg01_reduced = 0;
    int fold2_reduced = 0;
    int dom_reduced = 0;
    int twin_reduced = 0;
    int unconf_reduced = 0;
    int nt_reduced = 0;
    double kernel_s = 0.0;

    std::vector<uint8_t> unfold(const std::vector<uint8_t>& kernel_sol) const {
        std::vector<uint8_t> sol(total_dyn_verts, 0);
        for (int kv = 0; kv < kernel.N; ++kv) {
            if (kernel_sol[kv]) sol[kernel_to_dyn[kv]] = 1;
        }
        for (int i = static_cast<int>(ops.size()) - 1; i >= 0; --i) {
            const auto& op = ops[i];
            if (op.type == OP_INCLUDE) {
                sol[op.v] = 1;
            } else if (op.type == OP_FOLD2) {
                if (sol[op.z]) {
                    sol[op.u] = 1;
                    sol[op.w] = 1;
                    sol[op.v] = 0;
                } else {
                    sol[op.v] = 1;
                    sol[op.u] = 0;
                    sol[op.w] = 0;
                }
            } else if (op.type == OP_FOLD_TWIN3) {
                if (sol[op.z]) {
                    sol[op.a] = 1;
                    sol[op.b] = 1;
                    sol[op.c] = 1;
                    sol[op.u] = 0;
                    sol[op.v] = 0;
                } else {
                    sol[op.u] = 1;
                    sol[op.v] = 1;
                    sol[op.a] = 0;
                    sol[op.b] = 0;
                    sol[op.c] = 0;
                }
            }
        }
        sol.resize(orig_n);
        return sol;
    }
};

struct DynamicKernelizer {
    int orig_n = 0;
    std::vector<std::vector<int>> adj;
    std::vector<uint8_t> alive;
    std::vector<int> deg;
    int active_count = 0;

    std::vector<int> mark;
    int stamp = 1;
    std::vector<int> mark2;
    int stamp2 = 1;

    std::vector<FoldOp> ops;
    int fixed_offset = 0;
    int deg01_reduced = 0;
    int fold2_reduced = 0;
    int dom_reduced = 0;
    int twin_reduced = 0;
    int unconf_reduced = 0;
    int nt_reduced = 0;

    std::vector<int> low_q;
    std::vector<uint8_t> in_low_q;

    explicit DynamicKernelizer(const GraphCSR& g) : orig_n(g.N) {
        adj.resize(g.N);
        alive.assign(g.N, 1);
        deg.assign(g.N, 0);
        active_count = g.N;
        for (int u = 0; u < g.N; ++u) {
            int d = g.row_ptr[u + 1] - g.row_ptr[u];
            adj[u].assign(g.col_idx.begin() + g.row_ptr[u], g.col_idx.begin() + g.row_ptr[u + 1]);
            deg[u] = d;
        }
        mark.assign(g.N, 0);
        mark2.assign(g.N, 0);
        in_low_q.assign(g.N, 0);
        low_q.reserve(g.N);
    }

    inline void next_stamp() {
        if (++stamp >= 1000000000) {
            std::fill(mark.begin(), mark.end(), 0);
            stamp = 1;
        }
    }
    inline void next_stamp2() {
        if (++stamp2 >= 1000000000) {
            std::fill(mark2.begin(), mark2.end(), 0);
            stamp2 = 1;
        }
    }

    inline void enqueue_low(int v) {
        if (alive[v] && deg[v] <= 2 && !in_low_q[v]) {
            in_low_q[v] = 1;
            low_q.push_back(v);
        }
    }

    inline void compact_if_needed(int v) {
        if (static_cast<int>(adj[v].size()) > deg[v] * 2 + 12) {
            int w_pos = 0;
            for (int x : adj[v]) {
                if (alive[x]) adj[v][w_pos++] = x;
            }
            adj[v].resize(w_pos);
        }
    }

    void remove_vertex(int u) {
        if (!alive[u]) return;
        alive[u] = 0;
        --active_count;
        for (int w : adj[u]) {
            if (alive[w]) {
                --deg[w];
                if (deg[w] <= 2) enqueue_low(w);
            }
        }
        adj[u].clear();
        adj[u].shrink_to_fit();
        deg[u] = 0;
    }

    void include_vertex(int v) {
        if (!alive[v]) return;
        ops.push_back(FoldOp{OP_INCLUDE, -1, v, -1, -1, -1, -1, -1});
        ++fixed_offset;
        std::vector<int> nbrs;
        nbrs.reserve(deg[v]);
        for (int w : adj[v]) {
            if (alive[w]) nbrs.push_back(w);
        }
        remove_vertex(v);
        for (int w : nbrs) remove_vertex(w);
    }

    inline bool are_adjacent(int u, int v) {
        if (deg[u] > deg[v]) std::swap(u, v);
        compact_if_needed(u);
        for (int x : adj[u]) {
            if (alive[x] && x == v) return true;
        }
        return false;
    }

    int add_super_vertex(const std::vector<int>& sources) {
        int z = static_cast<int>(adj.size());
        adj.emplace_back();
        alive.push_back(1);
        deg.push_back(0);
        mark.push_back(0);
        mark2.push_back(0);
        in_low_q.push_back(0);
        ++active_count;

        next_stamp();
        mark[z] = stamp;
        std::vector<int> union_nbrs;
        for (int s : sources) {
            for (int x : adj[s]) {
                if (alive[x] && mark[x] != stamp) {
                    mark[x] = stamp;
                    union_nbrs.push_back(x);
                }
            }
        }
        adj[z] = union_nbrs;
        deg[z] = static_cast<int>(union_nbrs.size());
        for (int x : union_nbrs) {
            adj[x].push_back(z);
            ++deg[x];
        }
        if (deg[z] <= 2) enqueue_low(z);
        return z;
    }

    // Rule 1 + Rule 2 + Rule 3: Degree-0, Degree-1, Degree-2 Triangle & Exact Degree-2 Folding
    bool reduce_low_degree() {
        bool changed = false;
        size_t head = 0;
        while (head < low_q.size()) {
            int v = low_q[head++];
            in_low_q[v] = 0;
            if (!alive[v]) continue;

            if (deg[v] == 0) {
                include_vertex(v);
                ++deg01_reduced;
                changed = true;
            } else if (deg[v] == 1) {
                include_vertex(v);
                deg01_reduced += 2;
                changed = true;
            } else if (deg[v] == 2) {
                int u = -1, w = -1;
                for (int x : adj[v]) {
                    if (alive[x]) {
                        if (u == -1) u = x;
                        else { w = x; break; }
                    }
                }
                if (u == -1 || w == -1) continue;
                if (are_adjacent(u, w)) {
                    // Triangle clique {v, u, w}: v is simplicial => ALWAYS include v!
                    include_vertex(v);
                    deg01_reduced += 3;
                    changed = true;
                } else {
                    // Exact Degree-2 Non-Edge Folding: contract {v, u, w} -> z
                    // Remove v first (u, w stay alive briefly so we collect their neighbors)
                    remove_vertex(v);
                    // Temporarily mark u and w dead BEFORE union so neither appears in union_nbrs
                    alive[u] = 0; --active_count;
                    alive[w] = 0; --active_count;
                    // Collect neighbors of u and w while decrementing active degrees
                    next_stamp();
                    std::vector<int> union_nbrs;
                    union_nbrs.reserve(deg[u] + deg[w]);
                    for (int s : {u, w}) {
                        for (int x : adj[s]) {
                            if (alive[x]) {
                                --deg[x];
                                if (mark[x] != stamp) {
                                    mark[x] = stamp;
                                    union_nbrs.push_back(x);
                                }
                            }
                        }
                        adj[s].clear();
                        adj[s].shrink_to_fit();
                        deg[s] = 0;
                    }
                    int z = static_cast<int>(adj.size());
                    adj.push_back(union_nbrs);
                    alive.push_back(1);
                    deg.push_back(static_cast<int>(union_nbrs.size()));
                    mark.push_back(0);
                    mark2.push_back(0);
                    in_low_q.push_back(0);
                    ++active_count;
                    for (int x : union_nbrs) {
                        adj[x].push_back(z);
                        ++deg[x];
                        if (deg[x] <= 2) enqueue_low(x);
                    }
                    if (deg[z] <= 2) enqueue_low(z);
                    ops.push_back(FoldOp{OP_FOLD2, z, v, u, w, -1, -1, -1});
                    ++fixed_offset;
                    fold2_reduced += 2;
                    changed = true;
                }
            }
        }
        low_q.clear();
        return changed;
    }

    // Rule 4: Exact Neighborhood Dominance (if (u,v) in E and N[v] subset N[u], delete u)
    bool reduce_dominance(std::chrono::steady_clock::time_point deadline) {
        bool changed = false;
        int n_cur = static_cast<int>(adj.size());
        for (int v = 0; v < n_cur; ++v) {
            if ((v & 1023) == 0 && std::chrono::steady_clock::now() >= deadline) break;
            if (!alive[v] || deg[v] < 2 || deg[v] > 28) continue;
            compact_if_needed(v);
            next_stamp();
            mark[v] = stamp;
            std::vector<int> nbrs_v;
            nbrs_v.reserve(deg[v]);
            for (int x : adj[v]) {
                if (alive[x]) {
                    mark[x] = stamp;
                    nbrs_v.push_back(x);
                }
            }
            int dv = static_cast<int>(nbrs_v.size());
            // Candidate u dominated by v must be in N(v) and have deg[u] >= deg[v]
            for (int u : nbrs_v) {
                if (!alive[u] || deg[u] < dv) continue;
                compact_if_needed(u);
                int shared = 0;
                for (int y : adj[u]) {
                    if (alive[y] && mark[y] == stamp) ++shared;
                }
                // N[v] has size dv + 1; u is in N(v) and u not in N(u), so shared == dv means N[v] subset N[u]!
                if (shared == dv) {
                    remove_vertex(u);
                    ++dom_reduced;
                    changed = true;
                    // v's degree just dropped; re-check v if deg<=2
                    if (!alive[v] || deg[v] <= 2) break;
                    // Rebuild mark for updated N[v]
                    next_stamp();
                    mark[v] = stamp;
                    dv = 0;
                    for (int x : adj[v]) {
                        if (alive[x]) {
                            mark[x] = stamp;
                            ++dv;
                        }
                    }
                }
            }
        }
        return changed;
    }

    // Rule 5: Exact Degree-3 Twin Reduction
    bool reduce_twins(std::chrono::steady_clock::time_point deadline) {
        bool changed = false;
        int n_cur = static_cast<int>(adj.size());
        for (int u = 0; u < n_cur; ++u) {
            if ((u & 1023) == 0 && std::chrono::steady_clock::now() >= deadline) break;
            if (!alive[u] || deg[u] != 3) continue;
            int nb[3];
            int cnt = 0;
            for (int x : adj[u]) {
                if (alive[x]) {
                    nb[cnt++] = x;
                    if (cnt == 3) break;
                }
            }
            if (cnt != 3) continue;
            // Pick smallest-degree neighbor to scan for twin v
            int pivot = nb[0];
            if (deg[nb[1]] < deg[pivot]) pivot = nb[1];
            if (deg[nb[2]] < deg[pivot]) pivot = nb[2];
            if (deg[pivot] > 64) continue;

            next_stamp();
            mark[nb[0]] = stamp;
            mark[nb[1]] = stamp;
            mark[nb[2]] = stamp;

            int twin_v = -1;
            for (int cand : adj[pivot]) {
                if (cand == u || !alive[cand] || deg[cand] != 3) continue;
                int matches = 0;
                bool adj_to_u = false;
                for (int y : adj[cand]) {
                    if (!alive[y]) continue;
                    if (y == u) { adj_to_u = true; break; }
                    if (mark[y] == stamp) ++matches;
                }
                if (!adj_to_u && matches == 3) {
                    twin_v = cand;
                    break;
                }
            }
            if (twin_v == -1) continue;

            int a = nb[0], b = nb[1], c = nb[2];
            bool has_edge = are_adjacent(a, b) || are_adjacent(a, c) || are_adjacent(b, c);
            if (has_edge) {
                // Case 5a: Include both u and twin_v, delete {u, twin_v, a, b, c}
                include_vertex(u);
                if (alive[twin_v]) include_vertex(twin_v);
                twin_reduced += 5;
                changed = true;
            } else {
                // Case 5b: Independent {a, b, c}; fold {u, twin_v, a, b, c} -> z
                remove_vertex(u);
                remove_vertex(twin_v);
                alive[a] = 0; --active_count;
                alive[b] = 0; --active_count;
                alive[c] = 0; --active_count;
                next_stamp();
                std::vector<int> union_nbrs;
                for (int s : {a, b, c}) {
                    for (int x : adj[s]) {
                        if (alive[x]) {
                            --deg[x];
                            if (mark[x] != stamp) {
                                mark[x] = stamp;
                                union_nbrs.push_back(x);
                            }
                        }
                    }
                    adj[s].clear();
                    adj[s].shrink_to_fit();
                    deg[s] = 0;
                }
                int z = static_cast<int>(adj.size());
                adj.push_back(union_nbrs);
                alive.push_back(1);
                deg.push_back(static_cast<int>(union_nbrs.size()));
                mark.push_back(0);
                mark2.push_back(0);
                in_low_q.push_back(0);
                ++active_count;
                for (int x : union_nbrs) {
                    adj[x].push_back(z);
                    ++deg[x];
                    if (deg[x] <= 2) enqueue_low(x);
                }
                if (deg[z] <= 2) enqueue_low(z);
                ops.push_back(FoldOp{OP_FOLD_TWIN3, z, twin_v, u, -1, a, b, c});
                fixed_offset += 2;
                twin_reduced += 4;
                changed = true;
            }
        }
        return changed;
    }

    // Rule 6: Exact Unconfined Vertex Reduction (Xiao-Nagamochi 2013)
    bool reduce_unconfined(std::chrono::steady_clock::time_point deadline) {
        bool changed = false;
        int n_cur = static_cast<int>(adj.size());
        std::vector<int> S;
        std::vector<int> NS;
        std::vector<int> ns_s_cnt;
        S.reserve(16);
        NS.reserve(128);
        ns_s_cnt.assign(n_cur, 0);

        for (int v = 0; v < n_cur; ++v) {
            if ((v & 511) == 0 && std::chrono::steady_clock::now() >= deadline) break;
            if (!alive[v] || deg[v] < 3 || deg[v] > 18) continue;

            S.clear();
            NS.clear();
            next_stamp();   // mark[] == stamp => in S
            next_stamp2();  // mark2[] == stamp2 => in N[S]
            S.push_back(v);
            mark[v] = stamp;
            mark2[v] = stamp2;
            for (int u : adj[v]) {
                if (alive[u]) {
                    mark2[u] = stamp2;
                    ns_s_cnt[u] = 1;
                    NS.push_back(u);
                }
            }

            bool unconfined = false;
            for (int iter = 0; iter < 12; ++iter) {
                int best_out = 1000000;
                int best_w = -1;
                for (int u : NS) {
                    if (ns_s_cnt[u] != 1) continue;
                    compact_if_needed(u);
                    int out_cnt = 0;
                    int last_w = -1;
                    for (int w : adj[u]) {
                        if (alive[w] && mark2[w] != stamp2) {
                            ++out_cnt;
                            last_w = w;
                            if (out_cnt >= 2) break;
                        }
                    }
                    if (out_cnt == 0) {
                        unconfined = true;
                        break;
                    }
                    if (out_cnt == 1 && out_cnt < best_out) {
                        best_out = 1;
                        best_w = last_w;
                    }
                }
                if (unconfined) break;
                if (best_out != 1 || best_w == -1) break;

                // Extend S with best_w
                if (best_w >= static_cast<int>(ns_s_cnt.size())) break;
                S.push_back(best_w);
                mark[best_w] = stamp;
                mark2[best_w] = stamp2;
                for (int x : adj[best_w]) {
                    if (!alive[x] || x >= static_cast<int>(ns_s_cnt.size())) continue;
                    if (mark[x] == stamp) continue;
                    if (mark2[x] != stamp2) {
                        mark2[x] = stamp2;
                        ns_s_cnt[x] = 1;
                        NS.push_back(x);
                    } else {
                        ++ns_s_cnt[x];
                    }
                }
                if (NS.size() > 160) break;
            }
            // Clear ns_s_cnt entries touched
            for (int u : NS) ns_s_cnt[u] = 0;

            if (unconfined) {
                remove_vertex(v);
                ++unconf_reduced;
                changed = true;
            }
        }
        return changed;
    }

    // Rule 7: Exact Nemhauser-Trotter LP Half-Integrality Persistence via Hopcroft-Karp
    bool reduce_nemhauser_trotter() {
        if (active_count <= 0) return false;
        std::vector<int> act_nodes;
        act_nodes.reserve(active_count);
        std::vector<int> dyn_to_loc(adj.size(), -1);
        int64_t act_edges2 = 0;
        for (int u = 0; u < static_cast<int>(adj.size()); ++u) {
            if (alive[u]) {
                dyn_to_loc[u] = static_cast<int>(act_nodes.size());
                act_nodes.push_back(u);
                act_edges2 += deg[u];
            }
        }
        int nA = static_cast<int>(act_nodes.size());
        if (nA == 0 || act_edges2 == 0) return false;
        // Skip only if absurdly dense edge count > 4M directed edges
        if (act_edges2 > 4000000) return false;

        BipartiteHK hk;
        hk.nL = nA;
        hk.nR = nA;
        hk.row_ptr.assign(nA + 1, 0);
        hk.col_idx.reserve(static_cast<size_t>(act_edges2));
        for (int i = 0; i < nA; ++i) {
            int u = act_nodes[i];
            hk.row_ptr[i] = static_cast<int>(hk.col_idx.size());
            for (int w : adj[u]) {
                if (alive[w]) {
                    hk.col_idx.push_back(dyn_to_loc[w]);
                }
            }
        }
        hk.row_ptr[nA] = static_cast<int>(hk.col_idx.size());

        hk.max_matching();
        std::vector<uint8_t> visL, visR;
        hk.konig_reachability(visL, visR);

        std::vector<int> ones;
        std::vector<int> zeros;
        for (int i = 0; i < nA; ++i) {
            if (visL[i] && !visR[i]) {
                ones.push_back(act_nodes[i]);
            } else if (!visL[i] && visR[i]) {
                zeros.push_back(act_nodes[i]);
            }
        }
        if (ones.empty() && zeros.empty()) return false;

        for (int u : ones) {
            if (alive[u]) {
                ops.push_back(FoldOp{OP_INCLUDE, -1, u, -1, -1, -1, -1, -1});
                ++fixed_offset;
                remove_vertex(u);
                ++nt_reduced;
            }
        }
        for (int u : zeros) {
            if (alive[u]) {
                remove_vertex(u);
                ++nt_reduced;
            }
        }
        return true;
    }

    KernelResult run(double max_kernel_s) {
        auto t_start = std::chrono::steady_clock::now();
        auto deadline = t_start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(max_kernel_s));

        for (int v = 0; v < orig_n; ++v) {
            if (deg[v] <= 2) enqueue_low(v);
        }

        // Fixed-point kernelization loop
        for (int round = 0; round < 32; ++round) {
            bool any = false;
            if (reduce_low_degree()) any = true;
            if (active_count == 0 || std::chrono::steady_clock::now() >= deadline) break;

            if (reduce_dominance(deadline)) {
                any = true;
                reduce_low_degree();
            }
            if (active_count == 0 || std::chrono::steady_clock::now() >= deadline) break;

            if (reduce_twins(deadline)) {
                any = true;
                reduce_low_degree();
            }
            if (active_count == 0 || std::chrono::steady_clock::now() >= deadline) break;

            if (reduce_unconfined(deadline)) {
                any = true;
                reduce_low_degree();
            }
            if (active_count == 0 || std::chrono::steady_clock::now() >= deadline) break;

            if (!any || round == 0) {
                if (reduce_nemhauser_trotter()) {
                    any = true;
                    reduce_low_degree();
                }
            }
            if (!any || active_count == 0 || std::chrono::steady_clock::now() >= deadline) break;
        }
        reduce_low_degree();

        // Build compact CSR kernel
        KernelResult res;
        res.orig_n = orig_n;
        res.total_dyn_verts = static_cast<int>(adj.size());
        res.fixed_offset = fixed_offset;
        res.ops = std::move(ops);
        res.deg01_reduced = deg01_reduced;
        res.fold2_reduced = fold2_reduced;
        res.dom_reduced = dom_reduced;
        res.twin_reduced = twin_reduced;
        res.unconf_reduced = unconf_reduced;
        res.nt_reduced = nt_reduced;

        std::vector<int> dyn_to_k(adj.size(), -1);
        res.kernel_to_dyn.reserve(active_count);
        for (int u = 0; u < static_cast<int>(adj.size()); ++u) {
            if (alive[u]) {
                dyn_to_k[u] = static_cast<int>(res.kernel_to_dyn.size());
                res.kernel_to_dyn.push_back(u);
            }
        }
        int nk = static_cast<int>(res.kernel_to_dyn.size());
        res.kernel.N = nk;
        res.kernel.row_ptr.assign(nk + 1, 0);
        for (int i = 0; i < nk; ++i) {
            int u = res.kernel_to_dyn[i];
            res.kernel.row_ptr[i] = static_cast<int>(res.kernel.col_idx.size());
            next_stamp();
            for (int w : adj[u]) {
                if (alive[w] && mark[w] != stamp) {
                    mark[w] = stamp;
                    res.kernel.col_idx.push_back(dyn_to_k[w]);
                }
            }
        }
        res.kernel.row_ptr[nk] = static_cast<int>(res.kernel.col_idx.size());
        res.kernel.M = static_cast<int64_t>(res.kernel.col_idx.size()) / 2;
        res.kernel_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return res;
    }
};

// ============================================================================
// Baseline 1: Equal-Time Iterated Randomized Minimum-Degree Greedy MIS
// ============================================================================
struct GreedyResult {
    std::vector<uint8_t> best_sol;
    int best_size = 0;
    int64_t restarts = 0;
};

GreedyResult run_greedy_mindeg(
    const GraphCSR& g,
    double time_limit,
    std::chrono::steady_clock::time_point t0,
    uint64_t seed
) {
    GreedyResult res;
    res.best_sol.assign(g.N, 0);
    if (g.N == 0) return res;
    XorShift64 rng(seed);

    int max_deg = 0;
    for (int u = 0; u < g.N; ++u) max_deg = std::max(max_deg, g.row_ptr[u + 1] - g.row_ptr[u]);

    std::vector<int> cur_deg(g.N);
    std::vector<uint8_t> avail(g.N);
    std::vector<uint8_t> cur_sol(g.N);
    std::vector<std::vector<int>> buckets(max_deg + 1);

    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    do {
        for (auto& b : buckets) b.clear();
        for (int u = 0; u < g.N; ++u) {
            int d = g.row_ptr[u + 1] - g.row_ptr[u];
            cur_deg[u] = d;
            avail[u] = 1;
            cur_sol[u] = 0;
            buckets[d].push_back(u);
        }
        int cur_size = 0;
        int min_b = 0;
        int rem = g.N;

        while (rem > 0) {
            while (min_b <= max_deg && buckets[min_b].empty()) ++min_b;
            if (min_b > max_deg) break;
            auto& b = buckets[min_b];
            // Random tie-breaking among minimum-degree candidates
            int idx = rng.next_int(static_cast<int>(b.size()));
            int v = b[idx];
            b[idx] = b.back();
            b.pop_back();
            if (!avail[v] || cur_deg[v] != min_b) continue;

            // Select v into IS
            avail[v] = 0;
            cur_sol[v] = 1;
            ++cur_size;
            --rem;

            for (int e = g.row_ptr[v]; e < g.row_ptr[v + 1]; ++e) {
                int u = g.col_idx[e];
                if (!avail[u]) continue;
                avail[u] = 0;
                --rem;
                for (int e2 = g.row_ptr[u]; e2 < g.row_ptr[u + 1]; ++e2) {
                    int w = g.col_idx[e2];
                    if (avail[w]) {
                        int nd = --cur_deg[w];
                        buckets[nd].push_back(w);
                        if (nd < min_b) min_b = nd;
                    }
                }
            }
        }
        ++res.restarts;
        if (cur_size > res.best_size) {
            res.best_size = cur_size;
            res.best_sol = cur_sol;
        }
    } while (elapsed() < time_limit);

    return res;
}

// ============================================================================
// Dynamic-Weight (1,2)-Swap & (2,3)-Swap Local Search State (O(1) XOR Blocker)
// ============================================================================
struct MISLocalSearch {
    const GraphCSR& g;
    int N;
    XorShift64 rng;

    std::vector<uint8_t> in_is;
    std::vector<int> tight;        // # of neighbors currently in IS
    std::vector<int> xor_blk;      // XOR of neighbor IDs currently in IS (exact unique blocker when tight==1!)
    int cur_size = 0;

    // Free vertices (in_is==0 && tight==0)
    std::vector<int> free_list;
    std::vector<int> free_pos;

    // Active IS vertices (in_is==1)
    std::vector<int> is_list;
    std::vector<int> is_pos;

    // Tightness-1 vertices (in_is==0 && tight==1)
    std::vector<int> one_list;
    std::vector<int> one_pos;

    // Dynamic vertex penalty weights (frequency-based diversification)
    std::vector<uint32_t> pen;
    std::vector<int> mark;
    int stamp = 1;

    // Scratch buffers
    std::vector<int> cand;
    std::vector<int> sub_sel;
    std::vector<int> adj_tmp;

    int64_t swaps_12 = 0;
    int64_t swaps_23 = 0;
    int64_t perturbs = 0;

    MISLocalSearch(const GraphCSR& graph, uint64_t seed)
        : g(graph), N(graph.N), rng(seed),
          in_is(N, 0), tight(N, 0), xor_blk(N, 0),
          free_pos(N, -1), is_pos(N, -1), one_pos(N, -1),
          pen(N, 0), mark(N, 0) {
        free_list.reserve(N);
        is_list.reserve(N);
        one_list.reserve(N);
        cand.reserve(256);
        sub_sel.reserve(64);
        adj_tmp.reserve(256);
        reset_empty();
    }

    inline void next_stamp() {
        if (++stamp >= 1000000000) {
            std::fill(mark.begin(), mark.end(), 0);
            stamp = 1;
        }
    }

    inline void add_free(int u) {
        if (free_pos[u] == -1) {
            free_pos[u] = static_cast<int>(free_list.size());
            free_list.push_back(u);
        }
    }
    inline void rem_free(int u) {
        int p = free_pos[u];
        if (p != -1) {
            int last = free_list.back();
            free_list[p] = last;
            free_pos[last] = p;
            free_list.pop_back();
            free_pos[u] = -1;
        }
    }
    inline void add_one(int u) {
        if (one_pos[u] == -1) {
            one_pos[u] = static_cast<int>(one_list.size());
            one_list.push_back(u);
        }
    }
    inline void rem_one(int u) {
        int p = one_pos[u];
        if (p != -1) {
            int last = one_list.back();
            one_list[p] = last;
            one_pos[last] = p;
            one_list.pop_back();
            one_pos[u] = -1;
        }
    }
    inline void add_is_list(int u) {
        if (is_pos[u] == -1) {
            is_pos[u] = static_cast<int>(is_list.size());
            is_list.push_back(u);
        }
    }
    inline void rem_is_list(int u) {
        int p = is_pos[u];
        if (p != -1) {
            int last = is_list.back();
            is_list[p] = last;
            is_pos[last] = p;
            is_list.pop_back();
            is_pos[u] = -1;
        }
    }

    void reset_empty() {
        std::fill(in_is.begin(), in_is.end(), 0);
        std::fill(tight.begin(), tight.end(), 0);
        std::fill(xor_blk.begin(), xor_blk.end(), 0);
        std::fill(free_pos.begin(), free_pos.end(), -1);
        std::fill(is_pos.begin(), is_pos.end(), -1);
        std::fill(one_pos.begin(), one_pos.end(), -1);
        free_list.clear();
        is_list.clear();
        one_list.clear();
        cur_size = 0;
        for (int u = 0; u < N; ++u) add_free(u);
    }

    void add_vertex(int u) {
        in_is[u] = 1;
        ++cur_size;
        rem_free(u);
        rem_one(u);
        add_is_list(u);
        for (int e = g.row_ptr[u]; e < g.row_ptr[u + 1]; ++e) {
            int w = g.col_idx[e];
            int ot = tight[w]++;
            xor_blk[w] ^= u;
            if (!in_is[w]) {
                if (ot == 0) {
                    rem_free(w);
                    add_one(w);
                } else if (ot == 1) {
                    rem_one(w);
                }
            }
        }
    }

    void remove_vertex(int u) {
        in_is[u] = 0;
        --cur_size;
        rem_is_list(u);
        if (tight[u] == 0) add_free(u);
        else if (tight[u] == 1) add_one(u);
        for (int e = g.row_ptr[u]; e < g.row_ptr[u + 1]; ++e) {
            int w = g.col_idx[e];
            int nt = --tight[w];
            xor_blk[w] ^= u;
            if (!in_is[w]) {
                if (nt == 0) {
                    rem_one(w);
                    add_free(w);
                } else if (nt == 1) {
                    add_one(w);
                }
            }
        }
    }

    // Load a valid independent set vector cleanly
    void load_solution(const std::vector<uint8_t>& sol) {
        reset_empty();
        for (int u = 0; u < N; ++u) {
            if (sol[u] && tight[u] == 0) add_vertex(u);
        }
        maximize_greedy();
    }

    // Extend current IS greedily to maximal (preferring low degree / low penalty)
    void maximize_greedy() {
        while (!free_list.empty()) {
            int sz = static_cast<int>(free_list.size());
            int best_u = free_list[rng.next_int(sz)];
            if (sz > 1) {
                int samples = std::min(sz, 4);
                int best_deg = g.row_ptr[best_u + 1] - g.row_ptr[best_u];
                for (int s = 1; s < samples; ++s) {
                    int u = free_list[rng.next_int(sz)];
                    int du = g.row_ptr[u + 1] - g.row_ptr[u];
                    if (du < best_deg) {
                        best_deg = du;
                        best_u = u;
                    }
                }
            }
            add_vertex(best_u);
        }
    }

    // Fast randomized min-degree initial construction
    void init_greedy_mindeg() {
        reset_empty();
        int max_d = 0;
        for (int u = 0; u < N; ++u) max_d = std::max(max_d, g.row_ptr[u + 1] - g.row_ptr[u]);
        std::vector<int> cd(N);
        std::vector<std::vector<int>> bkt(max_d + 1);
        for (int u = 0; u < N; ++u) {
            cd[u] = g.row_ptr[u + 1] - g.row_ptr[u];
            bkt[cd[u]].push_back(u);
        }
        int mb = 0;
        while (!free_list.empty()) {
            while (mb <= max_d && bkt[mb].empty()) ++mb;
            if (mb > max_d) break;
            auto& b = bkt[mb];
            int idx = rng.next_int(static_cast<int>(b.size()));
            int v = b[idx];
            b[idx] = b.back();
            b.pop_back();
            if (in_is[v] || tight[v] > 0 || cd[v] != mb) continue;
            add_vertex(v);
            for (int e = g.row_ptr[v]; e < g.row_ptr[v + 1]; ++e) {
                int u = g.col_idx[e];
                if (tight[u] != 1) continue; // only neighbors that JUST became blocked!
                for (int e2 = g.row_ptr[u]; e2 < g.row_ptr[u + 1]; ++e2) {
                    int w = g.col_idx[e2];
                    if (!in_is[w] && tight[w] == 0 && cd[w] > 0) {
                        int nd = --cd[w];
                        bkt[nd].push_back(w);
                        if (nd < mb) mb = nd;
                    }
                }
            }
        }
        maximize_greedy();
    }

    // Try greedy MIS of size >= min_need inside `cand` (returns selected vertices in `sub_sel`)
    bool find_indep_in_cand(int min_need) {
        sub_sel.clear();
        int csz = static_cast<int>(cand.size());
        if (csz < min_need) return false;
        // Fast path for min_need == 2: check if any pair in cand is non-adjacent
        next_stamp();
        for (int u : cand) mark[u] = stamp;

        // Shuffle cand lightly for unbiased selection
        for (int i = csz - 1; i > 0; --i) {
            int j = rng.next_int(i + 1);
            std::swap(cand[i], cand[j]);
        }

        // Greedy selection inside induced subgraph of cand
        int blocked_stamp = stamp + 1;
        if (blocked_stamp >= 1000000000) {
            std::fill(mark.begin(), mark.end(), 0);
            stamp = 1;
            for (int u : cand) mark[u] = stamp;
            blocked_stamp = 2;
        }
        stamp = blocked_stamp;

        for (int u : cand) {
            if (mark[u] != blocked_stamp - 1) continue; // already blocked by chosen vertex
            sub_sel.push_back(u);
            mark[u] = blocked_stamp;
            for (int e = g.row_ptr[u]; e < g.row_ptr[u + 1]; ++e) {
                int w = g.col_idx[e];
                if (mark[w] == blocked_stamp - 1) mark[w] = blocked_stamp;
            }
        }
        return static_cast<int>(sub_sel.size()) >= min_need;
    }

    // Exhaustive (1,2)-Swap & (1,k)-Swap Local Search until (1,2)-local optimum
    void local_search_12(std::chrono::steady_clock::time_point deadline) {
        maximize_greedy();
        if (is_list.empty()) return;

        // Maintain queue of IS vertices that may admit a (1,2)-swap
        std::vector<int> q_is = is_list;
        // Shuffle initial order
        for (int i = static_cast<int>(q_is.size()) - 1; i > 0; --i) {
            int j = rng.next_int(i + 1);
            std::swap(q_is[i], q_is[j]);
        }
        std::vector<uint8_t> in_q(N, 0);
        for (int v : q_is) in_q[v] = 1;

        size_t head = 0;
        int steps = 0;
        while (head < q_is.size()) {
            if ((++steps & 1023) == 0 && std::chrono::steady_clock::now() >= deadline) break;
            int v = q_is[head++];
            in_q[v] = 0;
            if (!in_is[v]) continue;

            // Collect tightness-1 neighbors of v (these ALL become free if v is removed!)
            cand.clear();
            for (int e = g.row_ptr[v]; e < g.row_ptr[v + 1]; ++e) {
                int u = g.col_idx[e];
                if (!in_is[u] && tight[u] == 1) cand.push_back(u);
            }
            if (cand.size() < 2) continue;

            if (find_indep_in_cand(2)) {
                // Strictly improving (1, k)-swap (k >= 2)!
                remove_vertex(v);
                for (int u : sub_sel) {
                    if (!in_is[u] && tight[u] == 0) add_vertex(u);
                }
                maximize_greedy();
                ++swaps_12;

                // Re-enqueue IS vertices adjacent to newly changed neighborhood (distance <= 2)
                for (int u : sub_sel) {
                    if (in_is[u] && !in_q[u]) { in_q[u] = 1; q_is.push_back(u); }
                    for (int e = g.row_ptr[u]; e < g.row_ptr[u + 1]; ++e) {
                        int w = g.col_idx[e];
                        if (!in_is[w] && tight[w] == 1) {
                            int blk = xor_blk[w];
                            if (in_is[blk] && !in_q[blk]) {
                                in_q[blk] = 1;
                                q_is.push_back(blk);
                            }
                        }
                    }
                }
            }
        }
    }

    // Targeted (2,3)-Swap Local Search on tightness-2 bridges
    bool local_search_23_pass(std::chrono::steady_clock::time_point deadline, int max_probes) {
        if (is_list.size() < 2) return false;
        bool improved = false;
        int probes = 0;

        int is_n = static_cast<int>(is_list.size());
        for (int tries = 0; tries < max_probes && probes < max_probes; ++tries) {
            if ((tries & 63) == 0 && std::chrono::steady_clock::now() >= deadline) break;
            int v1 = is_list[rng.next_int(is_n)];
            if (!in_is[v1]) continue;

            // Find a tightness-2 neighbor `bridge` of v1 to locate a paired IS vertex v2!
            int bridge = -1;
            int deg1 = g.row_ptr[v1 + 1] - g.row_ptr[v1];
            if (deg1 <= 0) continue;
            int start_e = rng.next_int(deg1);
            for (int k = 0; k < deg1; ++k) {
                int w = g.col_idx[g.row_ptr[v1] + (start_e + k) % deg1];
                if (!in_is[w] && tight[w] == 2) {
                    bridge = w;
                    break;
                }
            }
            if (bridge == -1) continue;
            int v2 = xor_blk[bridge] ^ v1;
            if (v2 < 0 || v2 >= N || v2 == v1 || !in_is[v2]) continue;
            ++probes;

            // Collect all vertices freed if BOTH v1 and v2 are removed:
            //   {u in N(v1) : tight[u]==1} U {u in N(v2) : tight[u]==1} U {w in N(v1) cap N(v2) : tight[w]==2}
            cand.clear();
            next_stamp();
            for (int e = g.row_ptr[v1]; e < g.row_ptr[v1 + 1]; ++e) {
                int u = g.col_idx[e];
                if (!in_is[u]) {
                    if (tight[u] == 1 && mark[u] != stamp) {
                        mark[u] = stamp;
                        cand.push_back(u);
                    } else if (tight[u] == 2 && (xor_blk[u] ^ v1) == v2 && mark[u] != stamp) {
                        mark[u] = stamp;
                        cand.push_back(u);
                    }
                }
            }
            for (int e = g.row_ptr[v2]; e < g.row_ptr[v2 + 1]; ++e) {
                int u = g.col_idx[e];
                if (!in_is[u] && tight[u] == 1 && mark[u] != stamp) {
                    mark[u] = stamp;
                    cand.push_back(u);
                }
            }
            if (cand.size() < 3) continue;

            if (find_indep_in_cand(3)) {
                remove_vertex(v1);
                remove_vertex(v2);
                for (int u : sub_sel) {
                    if (!in_is[u] && tight[u] == 0) add_vertex(u);
                }
                maximize_greedy();
                ++swaps_23;
                improved = true;
                is_n = static_cast<int>(is_list.size());
                if (is_n < 2) break;
            }
        }
        return improved;
    }

    // Dynamic-Weight Forced-Insertion Perturbation (ARW + frequency penalty diversification)
    void perturb_forced_insert() {
        ++perturbs;
        // Increment penalty for a sample of current IS vertices (prevents cycling)
        int is_n = static_cast<int>(is_list.size());
        if (is_n > 0) {
            int bumps = std::min(is_n, 16);
            for (int i = 0; i < bumps; ++i) {
                int v = is_list[rng.next_int(is_n)];
                ++pen[v];
            }
        }

        // Choose strength: mostly 1 (plateau / mild kick), occasionally 2-4 (deep escape)
        int k_force = 1;
        double r = rng.uniform01();
        if (r < 0.12) k_force = 3;
        else if (r < 0.30) k_force = 2;
        else if (r < 0.34) k_force = 4;

        for (int f = 0; f < k_force; ++f) {
            int chosen = -1;
            // Prefer low-penalty tightness-1 vertices (zero-loss (1,1) plateau swaps!)
            if (!one_list.empty() && rng.uniform01() < 0.78) {
                int osz = static_cast<int>(one_list.size());
                int best_u = one_list[rng.next_int(osz)];
                uint32_t best_p = pen[best_u];
                int samples = std::min(osz, 5);
                for (int s = 1; s < samples; ++s) {
                    int u = one_list[rng.next_int(osz)];
                    if (pen[u] < best_p) {
                        best_p = pen[u];
                        best_u = u;
                    }
                }
                chosen = best_u;
            } else {
                // Tournament over arbitrary non-IS vertices preferring low tight + low penalty
                int best_u = -1;
                uint64_t best_score = std::numeric_limits<uint64_t>::max();
                for (int s = 0; s < 8; ++s) {
                    int u = rng.next_int(N);
                    if (in_is[u]) continue;
                    uint64_t sc = static_cast<uint64_t>(tight[u]) * 8ULL + pen[u];
                    if (sc < best_score) {
                        best_score = sc;
                        best_u = u;
                    }
                }
                chosen = best_u;
            }
            if (chosen == -1 || in_is[chosen]) continue;

            // Eject all IS neighbors of `chosen`, then insert `chosen`
            adj_tmp.clear();
            for (int e = g.row_ptr[chosen]; e < g.row_ptr[chosen + 1]; ++e) {
                int w = g.col_idx[e];
                if (in_is[w]) adj_tmp.push_back(w);
            }
            for (int w : adj_tmp) remove_vertex(w);
            if (!in_is[chosen] && tight[chosen] == 0) add_vertex(chosen);
        }
        maximize_greedy();
    }
};

// ============================================================================
// Evolutionary Recombination:
//   (A) Exact Konig / Hopcroft-Karp Symmetric-Difference Fusion on G[(A\B) U (B\A)]
//       (Mathematically guaranteed |C| >= max(|A|, |B|), zero degradation!)
//   (B) Balanced Label-Propagation Separator Exact Konig Splice on (A cap L) U (B cap R)
// ============================================================================
std::vector<uint8_t> exact_konig_union_fusion(
    const GraphCSR& g,
    const std::vector<uint8_t>& A,
    const std::vector<uint8_t>& B
) {
    int N = g.N;
    std::vector<uint8_t> child(N, 0);
    std::vector<int> AL, BR;
    std::vector<int> idxR(N, -1);
    for (int u = 0; u < N; ++u) {
        if (A[u] && B[u]) {
            child[u] = 1; // Shared intersection A cap B is conflict-free with both A\B and B\A!
        } else if (A[u]) {
            AL.push_back(u);
        } else if (B[u]) {
            idxR[u] = static_cast<int>(BR.size());
            BR.push_back(u);
        }
    }
    if (AL.empty() || BR.empty()) {
        for (int u : AL) child[u] = 1;
        for (int u : BR) child[u] = 1;
        return child;
    }

    BipartiteHK hk;
    hk.nL = static_cast<int>(AL.size());
    hk.nR = static_cast<int>(BR.size());
    hk.row_ptr.assign(hk.nL + 1, 0);
    for (int i = 0; i < hk.nL; ++i) {
        int u = AL[i];
        hk.row_ptr[i] = static_cast<int>(hk.col_idx.size());
        for (int e = g.row_ptr[u]; e < g.row_ptr[u + 1]; ++e) {
            int w = g.col_idx[e];
            if (idxR[w] != -1) hk.col_idx.push_back(idxR[w]);
        }
    }
    hk.row_ptr[hk.nL] = static_cast<int>(hk.col_idx.size());

    if (hk.col_idx.empty()) {
        for (int u : AL) child[u] = 1;
        for (int u : BR) child[u] = 1;
        return child;
    }
    hk.max_matching();
    std::vector<uint8_t> visL, visR;
    hk.konig_reachability(visL, visR);
    for (int i = 0; i < hk.nL; ++i) {
        if (visL[i]) child[AL[i]] = 1;
    }
    for (int j = 0; j < hk.nR; ++j) {
        if (!visR[j]) child[BR[j]] = 1;
    }
    return child;
}

std::vector<uint8_t> separator_konig_recombine(
    const GraphCSR& g,
    const std::vector<uint8_t>& A,
    const std::vector<uint8_t>& B,
    XorShift64& rng
) {
    // On dense graphs (avg degree >= 16) or 50% of calls on sparse graphs, use
    // Exact Konig Symmetric-Difference Fusion (strictly >= max(|A|, |B|) guarantee!)
    // On sparse graphs, alternate with Balanced Label-Propagation Separator Konig Splice
    // to stitch geographically disjoint regions of large meshes/networks!
    bool dense = (g.M > static_cast<int64_t>(g.N) * 8);
    if (dense || rng.uniform01() < 0.50) {
        return exact_konig_union_fusion(g, A, B);
    }

    int N = g.N;
    std::vector<uint8_t> side(N, 1); // 0 = L, 1 = R

    // 1. Build balanced BFS ball L (~40%..60% of vertices) from random seed
    int target_L = std::max(1, static_cast<int>(N * (0.35 + 0.30 * rng.uniform01())));
    std::vector<int> bfs;
    bfs.reserve(target_L + 16);
    int seed_v = rng.next_int(N);
    side[seed_v] = 0;
    bfs.push_back(seed_v);
    size_t head = 0;
    while (static_cast<int>(bfs.size()) < target_L) {
        if (head == bfs.size()) {
            int nxt = rng.next_int(N);
            while (side[nxt] == 0) nxt = (nxt + 1) % N;
            side[nxt] = 0;
            bfs.push_back(nxt);
        }
        int u = bfs[head++];
        int deg_u = g.row_ptr[u + 1] - g.row_ptr[u];
        if (deg_u == 0) continue;
        int off = rng.next_int(deg_u);
        for (int k = 0; k < deg_u && static_cast<int>(bfs.size()) < target_L; ++k) {
            int w = g.col_idx[g.row_ptr[u] + (off + k) % deg_u];
            if (side[w] == 1) {
                side[w] = 0;
                bfs.push_back(w);
            }
        }
    }

    // 2. Smooth separator with 2 boundary-minimizing label-propagation passes
    int cntL = static_cast<int>(bfs.size());
    int minL = std::max(1, N / 4);
    int maxL = std::min(N - 1, (3 * N) / 4);
    for (int pass = 0; pass < 2; ++pass) {
        for (int u = 0; u < N; ++u) {
            int n0 = 0, n1 = 0;
            for (int e = g.row_ptr[u]; e < g.row_ptr[u + 1]; ++e) {
                if (side[g.col_idx[e]] == 0) ++n0;
                else ++n1;
            }
            if (side[u] == 0 && n1 > n0 + 1 && cntL > minL) {
                side[u] = 1;
                --cntL;
            } else if (side[u] == 1 && n0 > n1 + 1 && cntL < maxL) {
                side[u] = 0;
                ++cntL;
            }
        }
    }

    // 3. Evaluate BOTH orientations (A on L, B on R) and (B on L, A on R) and pick larger Konig splice
    auto splice_dir = [&](const std::vector<uint8_t>& P1, const std::vector<uint8_t>& P2) {
        std::vector<int> AL, BR;
        std::vector<int> idxR(N, -1);
        for (int u = 0; u < N; ++u) {
            if (side[u] == 0 && P1[u]) {
                AL.push_back(u);
            } else if (side[u] == 1 && P2[u]) {
                idxR[u] = static_cast<int>(BR.size());
                BR.push_back(u);
            }
        }
        std::vector<uint8_t> ch(N, 0);
        int sz = 0;
        if (AL.empty() || BR.empty()) {
            for (int u : AL) { ch[u] = 1; ++sz; }
            for (int u : BR) { ch[u] = 1; ++sz; }
            return std::make_pair(std::move(ch), sz);
        }
        BipartiteHK hk;
        hk.nL = static_cast<int>(AL.size());
        hk.nR = static_cast<int>(BR.size());
        hk.row_ptr.assign(hk.nL + 1, 0);
        for (int i = 0; i < hk.nL; ++i) {
            int u = AL[i];
            hk.row_ptr[i] = static_cast<int>(hk.col_idx.size());
            for (int e = g.row_ptr[u]; e < g.row_ptr[u + 1]; ++e) {
                int w = g.col_idx[e];
                if (idxR[w] != -1) hk.col_idx.push_back(idxR[w]);
            }
        }
        hk.row_ptr[hk.nL] = static_cast<int>(hk.col_idx.size());
        if (hk.col_idx.empty()) {
            for (int u : AL) { ch[u] = 1; ++sz; }
            for (int u : BR) { ch[u] = 1; ++sz; }
            return std::make_pair(std::move(ch), sz);
        }
        hk.max_matching();
        std::vector<uint8_t> visL, visR;
        hk.konig_reachability(visL, visR);
        for (int i = 0; i < hk.nL; ++i) {
            if (visL[i]) { ch[AL[i]] = 1; ++sz; }
        }
        for (int j = 0; j < hk.nR; ++j) {
            if (!visR[j]) { ch[BR[j]] = 1; ++sz; }
        }
        return std::make_pair(std::move(ch), sz);
    };

    auto [c1, s1] = splice_dir(A, B);
    auto [c2, s2] = splice_dir(B, A);
    return (s1 >= s2) ? std::move(c1) : std::move(c2);
}

// ============================================================================
// Multi-Thread Search Driver on Target Graph (Original or Exact Kernel)
// ============================================================================
struct SearchStats {
    std::vector<uint8_t> best_sol;
    int best_size = 0;
    int64_t swaps_12 = 0;
    int64_t swaps_23 = 0;
    int64_t perturbs = 0;
    int64_t recomb_calls = 0;
    int64_t recomb_wins = 0;
};

SearchStats run_ils_or_memetic(
    const GraphCSR& g,
    bool enable_evo,
    double time_limit,
    int threads,
    std::chrono::steady_clock::time_point t0,
    uint64_t seed
) {
    SearchStats out;
    out.best_sol.assign(g.N, 0);
    if (g.N == 0) return out;

    auto deadline = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(time_limit));
    int n_threads = std::max(1, threads);

    // Shared elite pool for cooperative evolutionary recombination
    constexpr int MAX_ELITE = 12;
    std::vector<std::vector<uint8_t>> pool;
    std::vector<int> pool_size;
    std::vector<uint64_t> pool_hash;
    pool.reserve(MAX_ELITE);
    pool_size.reserve(MAX_ELITE);
    pool_hash.reserve(MAX_ELITE);

    auto hash_sol = [&](const std::vector<uint8_t>& s) -> uint64_t {
        uint64_t h = 1469598103934665603ULL;
        for (int i = 0; i < g.N; ++i) {
            if (s[i]) {
                h ^= static_cast<uint64_t>(i + 1) * 0x9e3779b97f4a7c15ULL;
                h *= 1099511628211ULL;
            }
        }
        return h;
    };

    std::atomic<int> global_best_sz{0};
    int64_t tot_s12 = 0, tot_s23 = 0, tot_pert = 0, tot_rc = 0, tot_rw = 0;

    #pragma omp parallel num_threads(n_threads)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        uint64_t tseed = seed ^ (0x517cc1b727220a95ULL * static_cast<uint64_t>(tid + 1));
        MISLocalSearch ls(g, tseed);

        std::vector<uint8_t> local_best(g.N, 0);
        int local_best_sz = 0;
        int64_t my_rc = 0, my_rw = 0;

        ls.init_greedy_mindeg();
        ls.local_search_12(deadline);
        ls.local_search_23_pass(deadline, 48);
        ls.local_search_12(deadline);

        auto record_candidate = [&](const std::vector<uint8_t>& sol, int sz, bool from_recomb) {
            if (sz > local_best_sz) {
                local_best_sz = sz;
                local_best = sol;
            }
            if (sz >= global_best_sz.load(std::memory_order_relaxed) - 2) {
                uint64_t h = hash_sol(sol);
                #pragma omp critical(elite_pool)
                {
                    if (sz > out.best_size) {
                        out.best_size = sz;
                        out.best_sol = sol;
                        global_best_sz.store(sz, std::memory_order_relaxed);
                        if (from_recomb) ++my_rw;
                    }
                    bool dup = false;
                    for (uint64_t ph : pool_hash) {
                        if (ph == h) { dup = true; break; }
                    }
                    if (!dup) {
                        if (static_cast<int>(pool.size()) < MAX_ELITE) {
                            pool.push_back(sol);
                            pool_size.push_back(sz);
                            pool_hash.push_back(h);
                        } else {
                            int worst = 0;
                            for (int i = 1; i < static_cast<int>(pool.size()); ++i) {
                                if (pool_size[i] < pool_size[worst]) worst = i;
                            }
                            if (sz >= pool_size[worst]) {
                                pool[worst] = sol;
                                pool_size[worst] = sz;
                                pool_hash[worst] = h;
                            }
                        }
                    }
                }
            }
        };

        record_candidate(ls.in_is, ls.cur_size, false);

        int no_imp = 0;
        int iter = 0;
        int recomb_period = (g.N >= 2000) ? 24 : 90;
        while (std::chrono::steady_clock::now() < deadline) {
            ++iter;
            bool did_recomb = false;

            // Evolutionary Exact Konig Fusion & Separator-Guided Recombination
            // Anchor Parent A = global best (or local best) and Parent B = diverse elite!
            if (enable_evo && no_imp >= recomb_period) {
                std::vector<uint8_t> pA, pB;
                bool ok = false;
                #pragma omp critical(elite_pool)
                {
                    if (pool.size() >= 2) {
                        // Anchor Parent A on the best elite in pool, Parent B on a distinct diverse elite
                        int best_idx = 0;
                        for (int i = 1; i < static_cast<int>(pool.size()); ++i) {
                            if (pool_size[i] > pool_size[best_idx]) best_idx = i;
                        }
                        int i1 = (ls.rng.uniform01() < 0.75) ? best_idx : ls.rng.next_int(static_cast<int>(pool.size()));
                        int i2 = ls.rng.next_int(static_cast<int>(pool.size()) - 1);
                        if (i2 >= i1) ++i2;
                        pA = pool[i1];
                        pB = pool[i2];
                        ok = true;
                    }
                }
                if (ok) {
                    ++my_rc;
                    did_recomb = true;
                    int pre_best = local_best_sz;
                    auto child = separator_konig_recombine(g, pA, pB, ls.rng);
                    ls.load_solution(child);
                    ls.local_search_12(deadline);
                    ls.local_search_23_pass(deadline, 40);
                    ls.local_search_12(deadline);
                    if (ls.cur_size > pre_best) {
                        ++my_rw;
                    }
                    no_imp = 0;
                    record_candidate(ls.in_is, ls.cur_size, true);
                }
            }

            if (!did_recomb) {
                // Restart from local best periodically if drifted far below best
                if (no_imp > 0 && (no_imp % 28 == 0)) {
                    if (ls.rng.uniform01() < 0.70) {
                        ls.load_solution(local_best);
                    } else {
                        ls.init_greedy_mindeg();
                        ls.local_search_12(deadline);
                    }
                }
                ls.perturb_forced_insert();
                ls.local_search_12(deadline);
                if (ls.cur_size >= local_best_sz - 1) {
                    if (ls.local_search_23_pass(deadline, 32)) {
                        ls.local_search_12(deadline);
                    }
                }
                if (ls.cur_size > local_best_sz) {
                    no_imp = 0;
                } else {
                    ++no_imp;
                }
                record_candidate(ls.in_is, ls.cur_size, false);
            }
        }

        #pragma omp critical(stats_merge)
        {
            tot_s12 += ls.swaps_12;
            tot_s23 += ls.swaps_23;
            tot_pert += ls.perturbs;
            tot_rc += my_rc;
            tot_rw += my_rw;
        }
    }

    out.swaps_12 = tot_s12;
    out.swaps_23 = tot_s23;
    out.perturbs = tot_pert;
    out.recomb_calls = tot_rc;
    out.recomb_wins = tot_rw;
    return out;
}

} // namespace bwmis

int main(int argc, char** argv) {
    using namespace bwmis;
    std::string graph_path;
    std::string mode = "bw_mis_prism";
    std::string out_sol;
    double time_limit = 3.0;
    int threads = 1;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--graph" && i + 1 < argc) graph_path = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--time" && i + 1 < argc) time_limit = std::stod(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--out-sol" && i + 1 < argc) out_sol = argv[++i];
    }

    if (graph_path.empty()) {
        std::cerr << "Usage: bw_mis_prism --graph <file.graph> --mode <greedy_mindeg|ls_nokernel|kernel_ls_noevo|bw_mis_prism> "
                  << "--time <sec> --threads <t> --seed <seed> [--out-sol <file.mis.sol>]\n";
        return 1;
    }

    GraphCSR g;
    if (!g.load_metis(graph_path)) {
        std::cerr << "Failed to load METIS graph: " << graph_path << "\n";
        return 1;
    }

    // Identical wall-clock timer t0 across ALL 4 modes (kernelization runs strictly inside budget!)
    auto t0 = std::chrono::steady_clock::now();

    std::vector<uint8_t> final_sol(g.N, 0);
    int kernel_n = g.N;
    int64_t kernel_m = g.M;
    double kernel_s = 0.0;
    int deg01_red = 0, fold2_red = 0, dom_red = 0, twin_red = 0, unconf_red = 0, nt_red = 0;
    bool proven_exact = false;
    int64_t swaps_12 = 0, swaps_23 = 0, perturbs = 0, recomb_calls = 0, recomb_wins = 0, restarts = 0;

    if (mode == "greedy_mindeg") {
        auto gr = run_greedy_mindeg(g, time_limit, t0, seed);
        final_sol = std::move(gr.best_sol);
        restarts = gr.restarts;
    } else if (mode == "ls_nokernel") {
        auto st = run_ils_or_memetic(g, false, time_limit, threads, t0, seed);
        final_sol = std::move(st.best_sol);
        swaps_12 = st.swaps_12;
        swaps_23 = st.swaps_23;
        perturbs = st.perturbs;
    } else if (mode == "kernel_ls_noevo" || mode == "bw_mis_prism") {
        bool enable_evo = (mode == "bw_mis_prism");
        DynamicKernelizer dk(g);
        KernelResult kr = dk.run(std::max(0.45, time_limit * 0.55));
        kernel_n = kr.kernel.N;
        kernel_m = kr.kernel.M;
        kernel_s = kr.kernel_s;
        deg01_red = kr.deg01_reduced;
        fold2_red = kr.fold2_reduced;
        dom_red = kr.dom_reduced;
        twin_red = kr.twin_reduced;
        unconf_red = kr.unconf_reduced;
        nt_red = kr.nt_reduced;

        std::vector<uint8_t> k_sol(kr.kernel.N, 0);
        if (kr.kernel.N == 0) {
            proven_exact = true;
        } else {
            auto st = run_ils_or_memetic(kr.kernel, enable_evo, time_limit, threads, t0, seed);
            k_sol = std::move(st.best_sol);
            swaps_12 = st.swaps_12;
            swaps_23 = st.swaps_23;
            perturbs = st.perturbs;
            recomb_calls = st.recomb_calls;
            recomb_wins = st.recomb_wins;
        }
        final_sol = kr.unfold(k_sol);
    } else {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 1;
    }

    int verified_sz = 0;
    if (!g.verify_is(final_sol, verified_sz)) {
        std::cerr << "INTERNAL ERROR: Invalid independent set produced!\n";
        return 2;
    }

    double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double kernel_red_pct = (g.N > 0) ? (100.0 * static_cast<double>(g.N - kernel_n) / static_cast<double>(g.N)) : 0.0;

    if (!out_sol.empty()) {
        std::ofstream fout(out_sol);
        if (!fout) {
            std::cerr << "Failed to open output certificate: " << out_sol << "\n";
            return 1;
        }
        for (int u = 0; u < g.N; ++u) {
            if (final_sol[u]) fout << (u + 1) << "\n";
        }
    }

    std::cout << std::fixed << std::setprecision(4)
              << "{\"mode\":\"" << mode << "\""
              << ",\"vertices\":" << g.N
              << ",\"edges\":" << g.M
              << ",\"mis_size\":" << verified_sz
              << ",\"mvc_size\":" << (g.N - verified_sz)
              << ",\"kernel_vertices\":" << kernel_n
              << ",\"kernel_edges\":" << kernel_m
              << ",\"kernel_reduction_pct\":" << kernel_red_pct
              << ",\"proven_exact\":" << (proven_exact ? "true" : "false")
              << ",\"kernel_s\":" << kernel_s
              << ",\"deg01_reduced\":" << deg01_red
              << ",\"fold2_reduced\":" << fold2_red
              << ",\"dom_reduced\":" << dom_red
              << ",\"twin_reduced\":" << twin_red
              << ",\"unconf_reduced\":" << unconf_red
              << ",\"nt_reduced\":" << nt_red
              << ",\"swaps_12\":" << swaps_12
              << ",\"swaps_23\":" << swaps_23
              << ",\"perturbs\":" << perturbs
              << ",\"recomb_calls\":" << recomb_calls
              << ",\"recomb_wins\":" << recomb_wins
              << ",\"restarts\":" << restarts
              << ",\"total_s\":" << total_s
              << "}\n";
    return 0;
}
