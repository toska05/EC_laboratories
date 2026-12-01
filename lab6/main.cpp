#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

struct Instance {
    int n;
    int k;
    vector<int> cost;
    vector<vector<int>> d;
};

Instance loadInstance(const string& path) {
    ifstream in(path);
    if (!in) {
        cerr << "unable to open the file: " << path << endl;
        exit(1);
    }
    vector<double> xs, ys;
    vector<int> cs;
    string line;
    while (getline(in, line)) {
        for (char& ch : line) {
            if (ch == ';' || ch == ',') ch = ' ';
        }
        istringstream ss(line);
        double x, y, c;
        if (ss >> x >> y >> c) {
            xs.push_back(x);
            ys.push_back(y);
            cs.push_back((int)c);
        }
    }
    Instance inst;
    inst.n = xs.size();
    inst.k = (inst.n + 1) / 2;
    inst.cost = cs;
    inst.d.assign(inst.n, vector<int>(inst.n, 0));
    for (int i = 0; i < inst.n; i++) {
        for (int j = 0; j < inst.n; j++) {
            double dx = xs[i] - xs[j];
            double dy = ys[i] - ys[j];
            inst.d[i][j] = (int)llround(sqrt(dx * dx + dy * dy));
        }
    }
    return inst;
}

long long objective(const Instance& I, const vector<int>& s) {
    long long total = 0;
    int m = s.size();
    for (int i = 0; i < m; i++) {
        total += I.d[s[i]][s[(i + 1) % m]] + I.cost[s[i]];
    }
    return total;
}

vector<int> randomSolution(const Instance& I, int start, mt19937& rng) {
    vector<int> all(I.n);
    for (int i = 0; i < I.n; i++) all[i] = i;
    shuffle(all.begin(), all.end(), rng);
    all.resize(I.k);
    return all;
}

vector<int> nearestEnd(const Instance& I, int start, mt19937& rng) {
    vector<int> path;
    path.push_back(start);
    vector<char> used(I.n, 0);
    used[start] = 1;
    while ((int)path.size() < I.k) {
        int last = path.back();
        int bestJ = -1;
        int bestVal = INT_MAX;
        for (int j = 0; j < I.n; j++) {
            if (used[j]) continue;
            int v = I.d[last][j] + I.cost[j];
            if (v < bestVal) {
                bestVal = v;
                bestJ = j;
            }
        }
        path.push_back(bestJ);
        used[bestJ] = 1;
    }
    return path;
}

vector<int> nearestAnyPosition(const Instance& I, int start, mt19937& rng) {
    vector<int> path;
    path.push_back(start);
    vector<char> used(I.n, 0);
    used[start] = 1;
    while ((int)path.size() < I.k) {
        int size = path.size();
        int bestJ = -1;
        int bestPos = -1;
        int bestVal = INT_MAX;
        for (int j = 0; j < I.n; j++) {
            if (used[j]) continue;
            for (int p = 0; p <= size; p++) {
                int delta;
                if (p == 0) {
                    delta = I.d[j][path[0]];
                } else if (p == size) {
                    delta = I.d[path[size - 1]][j];
                } else {
                    int a = path[p - 1];
                    int b = path[p];
                    delta = I.d[a][j] + I.d[j][b] - I.d[a][b];
                }
                delta += I.cost[j];
                if (delta < bestVal) {
                    bestVal = delta;
                    bestJ = j;
                    bestPos = p;
                }
            }
        }
        path.insert(path.begin() + bestPos, bestJ);
        used[bestJ] = 1;
    }
    return path;
}

vector<int> greedyCycle(const Instance& I, int start, mt19937& rng) {
    vector<int> cycle;
    cycle.push_back(start);
    vector<char> used(I.n, 0);
    used[start] = 1;
    int second = -1;
    int bestVal = INT_MAX;
    for (int j = 0; j < I.n; j++) {
        if (used[j]) continue;
        int v = I.d[start][j] + I.cost[j];
        if (v < bestVal) {
            bestVal = v;
            second = j;
        }
    }
    cycle.push_back(second);
    used[second] = 1;
    while ((int)cycle.size() < I.k) {
        int m = cycle.size();
        int bestJ = -1;
        int bestPos = -1;
        int best = INT_MAX;
        for (int j = 0; j < I.n; j++) {
            if (used[j]) continue;
            for (int i = 0; i < m; i++) {
                int a = cycle[i];
                int b = cycle[(i + 1) % m];
                int delta = I.d[a][j] + I.d[j][b] - I.d[a][b] + I.cost[j];
                if (delta < best) {
                    best = delta;
                    bestJ = j;
                    bestPos = i + 1;
                }
            }
        }
        cycle.insert(cycle.begin() + bestPos, bestJ);
        used[bestJ] = 1;
    }
    return cycle;
}

int insertionDelta(const Instance& I, const vector<int>& seq, int j, int p, bool cycleMode) {
    int m = seq.size();
    int delta;
    if (cycleMode) {
        int a = seq[p];
        int b = seq[(p + 1) % m];
        delta = I.d[a][j] + I.d[j][b] - I.d[a][b];
    } else if (p == 0) {
        delta = I.d[j][seq[0]];
    } else if (p == m) {
        delta = I.d[seq[m - 1]][j];
    } else {
        int a = seq[p - 1];
        int b = seq[p];
        delta = I.d[a][j] + I.d[j][b] - I.d[a][b];
    }
    return delta + I.cost[j];
}

vector<int> greedyRegret(const Instance& I, int start, double wRegret, double wCost, bool cycleMode) {
    vector<int> seq;
    seq.push_back(start);
    vector<char> used(I.n, 0);
    used[start] = 1;
    if (cycleMode) {
        int second = -1;
        int bestVal = INT_MAX;
        for (int j = 0; j < I.n; j++) {
            if (used[j]) continue;
            int v = I.d[start][j] + I.cost[j];
            if (v < bestVal) {
                bestVal = v;
                second = j;
            }
        }
        seq.push_back(second);
        used[second] = 1;
    }
    while ((int)seq.size() < I.k) {
        int m = seq.size();
        int positions = cycleMode ? m : m + 1;
        int chosenJ = -1;
        int chosenPos = -1;
        double bestScore = -1e18;
        for (int j = 0; j < I.n; j++) {
            if (used[j]) continue;
            int best = INT_MAX, second = INT_MAX, bestPos = -1;
            for (int p = 0; p < positions; p++) {
                int delta = insertionDelta(I, seq, j, p, cycleMode);
                if (delta < best) {
                    second = best;
                    best = delta;
                    bestPos = p;
                } else if (delta < second) {
                    second = delta;
                }
            }
            int regret = second - best;
            double score = wRegret * regret - wCost * best;
            if (score > bestScore) {
                bestScore = score;
                chosenJ = j;
                chosenPos = bestPos;
            }
        }
        int insertAt = cycleMode ? chosenPos + 1 : chosenPos;
        seq.insert(seq.begin() + insertAt, chosenJ);
        used[chosenJ] = 1;
    }
    return seq;
}

struct Move {
    int type;
    int a;
    int b;
};

int deltaInter(const Instance& I, const vector<int>& s, int i, int u) {
    int m = s.size();
    int v = s[i];
    int a = s[(i + m - 1) % m];
    int b = s[(i + 1) % m];
    return I.d[a][u] + I.d[u][b] - I.d[a][v] - I.d[v][b] + I.cost[u] - I.cost[v];
}

int deltaNodes(const Instance& I, const vector<int>& s, int i, int j) {
    int m = s.size();
    if (i == 0 && j == m - 1) {
        int x = s[m - 1], y = s[0];
        int p = s[m - 2], q = s[1];
        return I.d[p][y] + I.d[x][q] - I.d[p][x] - I.d[y][q];
    }
    int a = s[i], b = s[j];
    int pi = s[(i + m - 1) % m], ni = s[(i + 1) % m];
    int pj = s[(j + m - 1) % m], nj = s[(j + 1) % m];
    if (j == i + 1) {
        return I.d[pi][b] + I.d[a][nj] - I.d[pi][a] - I.d[b][nj];
    }
    return I.d[pi][b] + I.d[b][ni] + I.d[pj][a] + I.d[a][nj]
         - I.d[pi][a] - I.d[a][ni] - I.d[pj][b] - I.d[b][nj];
}

int deltaEdges(const Instance& I, const vector<int>& s, int i, int j) {
    int m = s.size();
    int a = s[i], b = s[i + 1];
    int c = s[j], e = s[(j + 1) % m];
    return I.d[a][c] + I.d[b][e] - I.d[a][b] - I.d[c][e];
}

int evalMove(const Instance& I, const vector<int>& s, const vector<int>& outside, const Move& mv, bool useEdges) {
    if (mv.type == 0) return deltaInter(I, s, mv.a, outside[mv.b]);
    return useEdges ? deltaEdges(I, s, mv.a, mv.b) : deltaNodes(I, s, mv.a, mv.b);
}

void applyMove(vector<int>& s, vector<int>& outside, const Move& mv, bool useEdges) {
    if (mv.type == 0) {
        swap(s[mv.a], outside[mv.b]);
    } else if (useEdges) {
        reverse(s.begin() + mv.a + 1, s.begin() + mv.b + 1);
    } else {
        swap(s[mv.a], s[mv.b]);
    }
}

vector<Move> buildMoves(int m, int outsideSize, bool useEdges) {
    vector<Move> moves;
    for (int i = 0; i < m; i++) {
        for (int t = 0; t < outsideSize; t++) {
            moves.push_back({0, i, t});
        }
    }
    for (int i = 0; i < m - 1; i++) {
        for (int j = i + 1; j < m; j++) {
            if (useEdges && (j - i < 2 || (i == 0 && j == m - 1))) continue;
            moves.push_back({1, i, j});
        }
    }
    return moves;
}

vector<int> outsideNodes(const Instance& I, const vector<int>& s) {
    vector<char> in(I.n, 0);
    for (int v : s) in[v] = 1;
    vector<int> outside;
    for (int j = 0; j < I.n; j++) {
        if (!in[j]) outside.push_back(j);
    }
    return outside;
}

long long lastEvals = 0;
int lastIters = 0;

void steepestSearch(const Instance& I, vector<int>& s, bool useEdges) {
    vector<int> outside = outsideNodes(I, s);
    vector<Move> moves = buildMoves(s.size(), outside.size(), useEdges);
    lastEvals = 0;
    lastIters = 0;
    while (true) {
        int bestDelta = 0;
        int bestIdx = -1;
        for (int idx = 0; idx < (int)moves.size(); idx++) {
            int delta = evalMove(I, s, outside, moves[idx], useEdges);
            if (delta < bestDelta) {
                bestDelta = delta;
                bestIdx = idx;
            }
        }
        lastEvals += moves.size();
        if (bestIdx < 0) break;
        applyMove(s, outside, moves[bestIdx], useEdges);
        lastIters++;
    }
}

void greedySearch(const Instance& I, vector<int>& s, bool useEdges, mt19937& rng) {
    vector<int> outside = outsideNodes(I, s);
    vector<Move> moves = buildMoves(s.size(), outside.size(), useEdges);
    int total = moves.size();
    bool improved = true;
    lastEvals = 0;
    lastIters = 0;
    while (improved) {
        improved = false;
        for (int idx = 0; idx < total; idx++) {
            uniform_int_distribution<int> dist(idx, total - 1);
            int r = dist(rng);
            swap(moves[idx], moves[r]);
            int delta = evalMove(I, s, outside, moves[idx], useEdges);
            lastEvals++;
            if (delta < 0) {
                applyMove(s, outside, moves[idx], useEdges);
                lastIters++;
                improved = true;
                break;
            }
        }
    }
}

struct Candidates {
    vector<vector<int>> intra;
    vector<vector<int>> inter;
};

vector<vector<int>> nearestLists(const Instance& I, int K, bool withCost) {
    vector<vector<int>> res(I.n);
    for (int a = 0; a < I.n; a++) {
        vector<int> others;
        for (int b = 0; b < I.n; b++) {
            if (b != a) others.push_back(b);
        }
        auto key = [&](int b) { return I.d[a][b] + (withCost ? I.cost[b] : 0); };
        stable_sort(others.begin(), others.end(), [&](int x, int y) { return key(x) < key(y); });
        others.resize(min(K, (int)others.size()));
        res[a] = others;
    }
    return res;
}

Candidates buildCandidates(const Instance& I, int kIntra, int kInter, bool costInIntra, bool costInInter) {
    Candidates c;
    c.intra = nearestLists(I, kIntra, costInIntra);
    c.inter = nearestLists(I, kInter, costInInter);
    return c;
}

void candidateSearch(const Instance& I, vector<int>& s, const Candidates& C) {
    int m = s.size();
    vector<int> pos(I.n, -1);
    for (int i = 0; i < m; i++) pos[s[i]] = i;
    lastEvals = 0;
    lastIters = 0;

    while (true) {
        int bestDelta = 0;
        int bestType = -1;
        int bestX = -1, bestY = -1;

        auto tryEdges = [&](int x, int y) {
            int lo = min(x, y), hi = max(x, y);
            if (hi - lo < 2 || (lo == 0 && hi == m - 1)) return;
            int delta = deltaEdges(I, s, lo, hi);
            lastEvals++;
            if (delta < bestDelta) {
                bestDelta = delta;
                bestType = 1;
                bestX = lo;
                bestY = hi;
            }
        };
        auto tryInter = [&](int x, int u) {
            int delta = deltaInter(I, s, x, u);
            lastEvals++;
            if (delta < bestDelta) {
                bestDelta = delta;
                bestType = 0;
                bestX = x;
                bestY = u;
            }
        };

        for (int i = 0; i < m; i++) {
            int a = s[i];
            int prev = (i + m - 1) % m;
            int next = (i + 1) % m;
            for (int b : C.intra[a]) {
                int j = pos[b];
                if (j < 0) continue;
                tryEdges(i, j);
                tryEdges(prev, (j + m - 1) % m);
            }
            for (int b : C.inter[a]) {
                if (pos[b] >= 0) continue;
                tryInter(next, b);
                tryInter(prev, b);
            }
        }

        if (bestType < 0) break;
        lastIters++;
        if (bestType == 0) {
            pos[s[bestX]] = -1;
            s[bestX] = bestY;
            pos[bestY] = bestX;
        } else {
            reverse(s.begin() + bestX + 1, s.begin() + bestY + 1);
            for (int t = bestX + 1; t <= bestY; t++) pos[s[t]] = t;
        }
    }
}

struct LMove {
    int delta;
    int type;
    int a, b, c, e;
    long long id;
};

struct LMWorse {
    bool operator()(const LMove& x, const LMove& y) const {
        if (x.delta != y.delta) return x.delta > y.delta;
        return x.id > y.id;
    }
};

long long lmMisses = 0;

void lmSearch(const Instance& I, vector<int>& s) {
    int m = s.size();
    int n = I.n;
    vector<int> pos(n, -1);
    for (int i = 0; i < m; i++) pos[s[i]] = i;
    vector<LMove> LM;
    vector<LMove> held;
    auto push = [&](const LMove& mv) {
        LM.push_back(mv);
        push_heap(LM.begin(), LM.end(), LMWorse());
    };
    long long nextId = 0;
    lastEvals = 0;
    lastIters = 0;

    auto nxt = [&](int v) { return s[(pos[v] + 1) % m]; };
    auto prv = [&](int v) { return s[(pos[v] + m - 1) % m]; };
    auto adjacent = [&](int u, int v) {
        return pos[u] >= 0 && pos[v] >= 0 && (nxt(u) == v || nxt(v) == u);
    };

    auto evalInter = [&](int x, int u) {
        int p = prv(x), q = nxt(x);
        int delta = I.d[p][u] + I.d[u][q] - I.d[p][x] - I.d[x][q] + I.cost[u] - I.cost[x];
        lastEvals++;
        if (delta < 0) push({delta, 0, x, u, p, q, nextId++});
    };
    auto evalEdges = [&](int a, int b, int c, int e) {
        int delta = I.d[a][c] + I.d[b][e] - I.d[a][b] - I.d[c][e];
        lastEvals++;
        if (delta < 0) push({delta, 1, a, b, c, e, nextId++});
    };

    auto evaluateAll = [&]() {
        LM.clear();
        held.clear();
        vector<int> outside;
        for (int v = 0; v < n; v++) {
            if (pos[v] < 0) outside.push_back(v);
        }
        for (int i = 0; i < m; i++) {
            for (int u : outside) evalInter(s[i], u);
        }
        for (int i = 0; i < m - 1; i++) {
            for (int j = i + 1; j < m; j++) {
                if (j - i < 2 || (i == 0 && j == m - 1)) continue;
                int a = s[i], b = s[i + 1], c = s[j], e = s[(j + 1) % m];
                evalEdges(a, b, c, e);
                evalEdges(a, b, e, c);
            }
        }
    };

    auto evaluateNew = [&](const vector<int>& T, const vector<pair<int, int>>& newEdges, int freed) {
        for (int t : T) {
            for (int u = 0; u < n; u++) {
                if (pos[u] < 0) evalInter(t, u);
            }
        }
        if (freed >= 0) {
            for (int i = 0; i < m; i++) {
                int y = s[i];
                if (find(T.begin(), T.end(), y) == T.end()) evalInter(y, freed);
            }
        }
        for (int k = 0; k < (int)newEdges.size(); k++) {
            int u = newEdges[k].first, v = newEdges[k].second;
            for (int i = 0; i < m; i++) {
                int c = s[i], e = s[(i + 1) % m];
                if (c == u || c == v || e == u || e == v) continue;
                bool seen = false;
                for (int kk = 0; kk < k; kk++) {
                    int f = newEdges[kk].first, g = newEdges[kk].second;
                    if ((c == f && e == g) || (c == g && e == f)) seen = true;
                }
                if (seen) continue;
                evalEdges(u, v, c, e);
                evalEdges(u, v, e, c);
            }
        }
    };

    auto reversePart = [&](int i, int j) {
        int lo, hi;
        if (i < j) {
            lo = i + 1;
            hi = j;
        } else {
            lo = j + 1;
            hi = i;
        }
        reverse(s.begin() + lo, s.begin() + hi + 1);
        for (int t = lo; t <= hi; t++) pos[s[t]] = t;
    };

    evaluateAll();
    bool afterRefresh = false;
    while (true) {
        bool applied = false;
        while (!LM.empty()) {
            pop_heap(LM.begin(), LM.end(), LMWorse());
            LMove mv = LM.back();
            LM.pop_back();
            if (mv.type == 0) {
                int x = mv.a, u = mv.b;
                if (pos[x] < 0 || pos[u] >= 0) continue;
                int p = prv(x), q = nxt(x);
                if (!((p == mv.c && q == mv.e) || (p == mv.e && q == mv.c))) continue;
                int i = pos[x];
                s[i] = u;
                pos[x] = -1;
                pos[u] = i;
                lastIters++;
                evaluateNew({p, u, q}, {{p, u}, {u, q}}, x);
                applied = true;
                break;
            } else {
                int a = mv.a, b = mv.b, c = mv.c, e = mv.e;
                if (!adjacent(a, b) || !adjacent(c, e)) continue;
                bool dir1 = (nxt(a) == b);
                bool dir2 = (nxt(c) == e);
                if (dir1 != dir2) {
                    held.push_back(mv);
                    continue;
                }
                if (dir1) reversePart(pos[a], pos[c]);
                else reversePart(pos[b], pos[e]);
                lastIters++;
                evaluateNew({a, b, c, e}, {{a, c}, {b, e}}, -1);
                applied = true;
                break;
            }
        }
        for (const LMove& h : held) push(h);
        held.clear();
        if (applied) {
            if (afterRefresh) lmMisses++;
            afterRefresh = false;
            continue;
        }
        if (afterRefresh) break;
        evaluateAll();
        afterRefresh = true;
    }
}


using Clock = chrono::steady_clock;

double msSince(Clock::time_point t0) {
    return chrono::duration<double, milli>(Clock::now() - t0).count();
}

// ---------- perturbations for ILS ----------

struct Perturbation {
    string name;
    int type;      // 1 - double bridge + node exchanges, 2 - random moves, 3 - segment replacement
    int strength;  // number of exchanges / moves / segment length
};

// random node exchange: a random selected node is replaced by a random not selected node
void randomExchange(const Instance& I, vector<int>& s, vector<int>& outside, mt19937& rng) {
    int i = uniform_int_distribution<int>(0, s.size() - 1)(rng);
    int t = uniform_int_distribution<int>(0, outside.size() - 1)(rng);
    swap(s[i], outside[t]);
}

// random two-edges exchange: reverse a random part of the cycle
void randomTwoOpt(vector<int>& s, mt19937& rng) {
    int m = s.size();
    int i = uniform_int_distribution<int>(0, m - 1)(rng);
    int j = uniform_int_distribution<int>(0, m - 1)(rng);
    if (i > j) swap(i, j);
    if (j - i < 2) return;
    reverse(s.begin() + i + 1, s.begin() + j + 1);
}

// double bridge: A B C D -> A C B D (three random cut points)
void doubleBridge(vector<int>& s, mt19937& rng) {
    int m = s.size();
    vector<int> cuts;
    while ((int)cuts.size() < 3) {
        int c = uniform_int_distribution<int>(1, m - 1)(rng);
        if (find(cuts.begin(), cuts.end(), c) == cuts.end()) cuts.push_back(c);
    }
    sort(cuts.begin(), cuts.end());
    vector<int> res;
    res.reserve(m);
    res.insert(res.end(), s.begin(), s.begin() + cuts[0]);
    res.insert(res.end(), s.begin() + cuts[1], s.begin() + cuts[2]);
    res.insert(res.end(), s.begin() + cuts[0], s.begin() + cuts[1]);
    res.insert(res.end(), s.begin() + cuts[2], s.end());
    s = res;
}

void perturb(const Instance& I, vector<int>& s, const Perturbation& P, mt19937& rng) {
    vector<int> outside = outsideNodes(I, s);
    int m = s.size();
    if (P.type == 1) {
        doubleBridge(s, rng);
        for (int r = 0; r < P.strength; r++) randomExchange(I, s, outside, rng);
    } else if (P.type == 2) {
        for (int r = 0; r < P.strength; r++) {
            if (rng() & 1) randomExchange(I, s, outside, rng);
            else randomTwoOpt(s, rng);
        }
    } else {
        // remove a random segment of L consecutive nodes and put L random
        // not selected nodes (in random order) in its place
        int L = min(P.strength, (int)outside.size());
        int start = uniform_int_distribution<int>(0, m - 1)(rng);
        shuffle(outside.begin(), outside.end(), rng);
        for (int t = 0; t < L; t++) s[(start + t) % m] = outside[t];
    }
}

// ---------- MSLS and ILS ----------

struct RunResult {
    vector<int> sol;
    long long value;
    double ms;
    int lsRuns;
};

RunResult msls(const Instance& I, int iterations, mt19937& rng) {
    auto t0 = Clock::now();
    RunResult best{{}, LLONG_MAX, 0, 0};
    for (int it = 0; it < iterations; it++) {
        vector<int> s = randomSolution(I, 0, rng);
        lmSearch(I, s);
        long long v = objective(I, s);
        if (v < best.value) {
            best.value = v;
            best.sol = s;
        }
    }
    best.lsRuns = iterations;
    best.ms = msSince(t0);
    return best;
}

RunResult ils(const Instance& I, double budgetMs, const Perturbation& P, mt19937& rng) {
    auto t0 = Clock::now();
    vector<int> x = randomSolution(I, 0, rng);
    lmSearch(I, x);
    long long fx = objective(I, x);
    int runs = 1;
    while (msSince(t0) < budgetMs) {
        vector<int> y = x;
        perturb(I, y, P, rng);
        lmSearch(I, y);
        runs++;
        long long fy = objective(I, y);
        if (fy < fx) {
            x = y;
            fx = fy;
        }
    }
    return {x, fx, msSince(t0), runs};
}

// ---------- experiment ----------

struct Method {
    string name;
    function<vector<int>(const Instance&, int, mt19937&)> func;
    bool perStartNode;
};

struct Stats {
    long long minV, maxV;
    double avgV;
    double minT, maxT, avgT;
};

string instanceName(const string& path) {
    size_t slash = path.find_last_of("/\\");
    string name = (slash == string::npos) ? path : path.substr(slash + 1);
    size_t dot = name.find_last_of('.');
    if (dot != string::npos) name = name.substr(0, dot);
    return name;
}

const int MSLS_ITERATIONS = 400;
const int RUNS = 20;

// the perturbation chosen after the tuning (see results/tuning.csv)
const Perturbation CHOSEN = {"db_exch_5", 1, 5};

vector<Perturbation> tuningSet() {
    return {
        {"db_exch_0", 1, 0},   {"db_exch_3", 1, 3},   {"db_exch_5", 1, 5},   {"db_exch_10", 1, 10},
        {"moves_5", 2, 5},     {"moves_10", 2, 10},   {"moves_20", 2, 20},   {"moves_40", 2, 40},
        {"segment_5", 3, 5},   {"segment_10", 3, 10}, {"segment_20", 3, 20}, {"segment_40", 3, 40},
    };
}

void tune(const vector<string>& files) {
    const int TUNE_RUNS = 5;
    filesystem::create_directories("results");
    ofstream out("results/tuning.csv");
    out << "instance,perturbation,type,strength,runs,min,max,avg,avg_ls_runs,budget_ms\n";
    for (const string& file : files) {
        Instance inst = loadInstance(file);
        string iname = instanceName(file);
        mt19937 rngM(99);
        double budget = 0;
        for (int r = 0; r < 3; r++) budget += msls(inst, MSLS_ITERATIONS, rngM).ms;
        budget /= 3;
        cout << iname << " MSLS time (tuning budget): " << budget << " ms" << endl;
        for (const Perturbation& P : tuningSet()) {
            mt19937 rng(4242);
            long long mn = LLONG_MAX, mx = LLONG_MIN;
            double sum = 0, sumRuns = 0;
            for (int r = 0; r < TUNE_RUNS; r++) {
                RunResult res = ils(inst, budget, P, rng);
                mn = min(mn, res.value);
                mx = max(mx, res.value);
                sum += res.value;
                sumRuns += res.lsRuns;
            }
            cout << setw(14) << P.name << "  avg " << fixed << setprecision(1) << sum / TUNE_RUNS
                 << " (" << mn << " - " << mx << ")  LS runs " << sumRuns / TUNE_RUNS << endl;
            out << iname << "," << P.name << "," << P.type << "," << P.strength << "," << TUNE_RUNS << ","
                << mn << "," << mx << "," << fixed << setprecision(1) << sum / TUNE_RUNS << ","
                << sumRuns / TUNE_RUNS << "," << budget << "\n";
        }
    }
}

int main(int argc, char* argv[]) {
    vector<string> files;
    bool tuning = false;
    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        if (a == "--tune") tuning = true;
        else files.push_back(a);
    }
    if (files.empty()) {
        files.push_back("../data/TSPA.csv");
        files.push_back("../data/TSPB.csv");
    }
    if (tuning) {
        tune(files);
        return 0;
    }

    vector<Method> methods = {
        {"random", randomSolution, false},
        {"nn_end", nearestEnd, true},
        {"nn_any", nearestAnyPosition, true},
        {"greedy_cycle", greedyCycle, true},
        {"nn_any_regret", [](const Instance& I, int s, mt19937&) { return greedyRegret(I, s, 1.0, 0.0, false); }, true},
        {"greedy_cycle_regret", [](const Instance& I, int s, mt19937&) { return greedyRegret(I, s, 1.0, 0.0, true); }, true},
        {"nn_any_weighted", [](const Instance& I, int s, mt19937&) { return greedyRegret(I, s, 1.0, 1.0, false); }, true},
        {"greedy_cycle_weighted", [](const Instance& I, int s, mt19937&) { return greedyRegret(I, s, 1.0, 1.0, true); }, true},
        {"nn_any_weighted_1_2", [](const Instance& I, int s, mt19937&) { return greedyRegret(I, s, 1.0, 2.0, false); }, true},
        {"greedy_cycle_weighted_1_2", [](const Instance& I, int s, mt19937&) { return greedyRegret(I, s, 1.0, 2.0, true); }, true},
        {"nn_any_weighted_2_1", [](const Instance& I, int s, mt19937&) { return greedyRegret(I, s, 2.0, 1.0, false); }, true},
        {"greedy_cycle_weighted_2_1", [](const Instance& I, int s, mt19937&) { return greedyRegret(I, s, 2.0, 1.0, true); }, true}
    };

    const int LS_RUNS = 200;
    mt19937 rng(12345);
    mt19937 rngLS(777);

    filesystem::create_directories("results");
    ofstream summary("results/results.csv");
    summary << "instance,method,min,max,avg,time_min_ms,time_max_ms,time_avg_ms\n";
    ofstream ilsStats("results/ils_stats.csv");
    ilsStats << "instance,method,perturbation,budget_ms,ls_runs_min,ls_runs_max,ls_runs_avg\n";

    for (const string& file : files) {
        Instance inst = loadInstance(file);
        string iname = instanceName(file);
        cout << "instance " << iname << " n=" << inst.n << " k=" << inst.k << endl;

        auto record = [&](const string& name, const Stats& st, const vector<int>& bestSol) {
            cout << setw(28) << name << "  obj: " << fixed << setprecision(1) << st.avgV
                 << " (" << st.minV << " - " << st.maxV << ")  time[ms]: "
                 << setprecision(3) << st.avgT << " (" << st.minT << " - " << st.maxT << ")" << endl;
            summary << iname << "," << name << "," << st.minV << "," << st.maxV << ","
                    << fixed << setprecision(1) << st.avgV << ","
                    << setprecision(4) << st.minT << "," << st.maxT << "," << st.avgT << "\n";
            ofstream out("results/best_" + iname + "_" + name + ".txt");
            for (int v : bestSol) out << v << "\n";
        };

        // construction heuristics (to find and report the best one)
        int bestGreedyIdx = -1;
        double bestGreedyAvg = 1e18;
        for (int mi = 0; mi < (int)methods.size(); mi++) {
            const Method& m = methods[mi];
            int runs = m.perStartNode ? inst.n : LS_RUNS;
            Stats st{LLONG_MAX, LLONG_MIN, 0, 1e18, 0, 0};
            vector<int> bestSol;
            double sum = 0, sumT = 0;
            for (int r = 0; r < runs; r++) {
                auto t0 = Clock::now();
                vector<int> sol = m.func(inst, m.perStartNode ? r : 0, rng);
                double ms = msSince(t0);
                long long val = objective(inst, sol);
                sum += val;
                sumT += ms;
                st.minT = min(st.minT, ms);
                st.maxT = max(st.maxT, ms);
                st.maxV = max(st.maxV, val);
                if (val < st.minV) {
                    st.minV = val;
                    bestSol = sol;
                }
            }
            st.avgV = sum / runs;
            st.avgT = sumT / runs;
            record(m.name, st, bestSol);
            if (m.perStartNode && st.avgV < bestGreedyAvg) {
                bestGreedyAvg = st.avgV;
                bestGreedyIdx = mi;
            }
        }
        cout << "best construction heuristic: " << methods[bestGreedyIdx].name << endl;

        // basic LS (steepest, list of moves) from random and from greedy starts, 200 runs
        mt19937 rngStart(2024);
        for (int greedyStart = 0; greedyStart < 2; greedyStart++) {
            Stats st{LLONG_MAX, LLONG_MIN, 0, 1e18, 0, 0};
            vector<int> bestSol;
            double sum = 0, sumT = 0;
            for (int r = 0; r < LS_RUNS; r++) {
                vector<int> sol = greedyStart ? methods[bestGreedyIdx].func(inst, r, rngLS)
                                              : randomSolution(inst, 0, rngStart);
                auto t0 = Clock::now();
                lmSearch(inst, sol);
                double ms = msSince(t0);
                long long val = objective(inst, sol);
                sum += val;
                sumT += ms;
                st.minT = min(st.minT, ms);
                st.maxT = max(st.maxT, ms);
                st.maxV = max(st.maxV, val);
                if (val < st.minV) {
                    st.minV = val;
                    bestSol = sol;
                }
            }
            st.avgV = sum / LS_RUNS;
            st.avgT = sumT / LS_RUNS;
            record(greedyStart ? "lm_edges_greedy" : "lm_edges_random", st, bestSol);
        }

        // MSLS: 20 runs, each = best of 400 LS runs from random solutions
        auto summarize = [&](const vector<RunResult>& res, Stats& st, vector<int>& bestSol) {
            st = {LLONG_MAX, LLONG_MIN, 0, 1e18, 0, 0};
            double sum = 0, sumT = 0;
            for (const RunResult& r : res) {
                sum += r.value;
                sumT += r.ms;
                st.minT = min(st.minT, r.ms);
                st.maxT = max(st.maxT, r.ms);
                st.maxV = max(st.maxV, r.value);
                if (r.value < st.minV) {
                    st.minV = r.value;
                    bestSol = r.sol;
                }
            }
            st.avgV = sum / res.size();
            st.avgT = sumT / res.size();
        };

        mt19937 rngMsls(1000);
        vector<RunResult> mslsRes;
        for (int r = 0; r < RUNS; r++) mslsRes.push_back(msls(inst, MSLS_ITERATIONS, rngMsls));
        Stats mslsSt;
        vector<int> mslsBest;
        summarize(mslsRes, mslsSt, mslsBest);
        record("msls", mslsSt, mslsBest);
        double budget = mslsSt.avgT;
        ilsStats << iname << ",msls,-," << fixed << setprecision(1) << budget << ","
                 << MSLS_ITERATIONS << "," << MSLS_ITERATIONS << "," << MSLS_ITERATIONS << "\n";

        // ILS: 20 runs, time limit = average time of MSLS
        mt19937 rngIls(2000);
        vector<RunResult> ilsRes;
        for (int r = 0; r < RUNS; r++) ilsRes.push_back(ils(inst, budget, CHOSEN, rngIls));
        Stats ilsSt;
        vector<int> ilsBest;
        summarize(ilsRes, ilsSt, ilsBest);
        record("ils", ilsSt, ilsBest);
        int rmin = INT_MAX, rmax = 0;
        double rsum = 0;
        for (const RunResult& r : ilsRes) {
            rmin = min(rmin, r.lsRuns);
            rmax = max(rmax, r.lsRuns);
            rsum += r.lsRuns;
        }
        cout << "   ILS budget " << budget << " ms, LS runs: " << rsum / RUNS
             << " (" << rmin << " - " << rmax << ")" << endl;
        ilsStats << iname << ",ils," << CHOSEN.name << "," << fixed << setprecision(1) << budget << ","
                 << rmin << "," << rmax << "," << rsum / RUNS << "\n";
    }
    return 0;
}
