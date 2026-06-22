/**
 * GPU集群训练任务调度器 - 优化版
 * 策略：优先级贪心 + 词典序选择（最早开始时间 → 最优资源适配 → 最小完工延伸）
 */
#include <iostream>
#include <vector>
#include <algorithm>
#include <tuple>
#include <climits>
#include <cmath>
#include <limits>
using namespace std;

struct ScheduledTask {
    int start, end;
    int u, c, m;
};

struct Server {
    int G, VG, C, R;
    vector<ScheduledTask> tasks;

    Server(int g, int vg, int c, int r) : G(g), VG(vg), C(c), R(r) {}

    int minGPU(int g, int v) const {
        if (v <= 0) return g;
        int need = (v + VG - 1) / VG;
        return max(g, need);
    }

    bool canFitStatic(int u, int c, int m) const {
        return u <= G && c <= C && m <= R;
    }

    // 扫描线检查，返回(是否可行, 冲突跳转点)
    pair<bool, int> canScheduleWithJump(int start, int duration, int u, int c, int m) const {
        int end = start + duration - 1;

        vector<const ScheduledTask*> overlaps;
        overlaps.reserve(tasks.size());
        for (const auto& t : tasks) {
            if (t.start <= end && t.end >= start) {
                overlaps.push_back(&t);
            }
        }
        if (overlaps.empty()) return {true, -1};

        vector<int> timePoints;
        timePoints.push_back(start);
        timePoints.push_back(end + 1);
        for (const auto* t : overlaps) {
            if (t->start >= start && t->start <= end + 1)
                timePoints.push_back(t->start);
            if (t->end + 1 >= start && t->end + 1 <= end + 1)
                timePoints.push_back(t->end + 1);
        }

        sort(timePoints.begin(), timePoints.end());
        timePoints.erase(unique(timePoints.begin(), timePoints.end()), timePoints.end());

        for (size_t i = 0; i + 1 < timePoints.size(); i++) {
            int segStart = timePoints[i];
            int segEnd = timePoints[i + 1] - 1;
            if (segStart > segEnd) continue;

            int gUsed = 0, cUsed = 0, rUsed = 0;
            for (const auto* t : overlaps) {
                if (t->start <= segEnd && t->end >= segStart) {
                    gUsed += t->u;
                    cUsed += t->c;
                    rUsed += t->m;
                }
            }
            if (gUsed + u > G || cUsed + c > C || rUsed + m > R) {
                int maxEnd = -1;
                for (const auto* t : overlaps) {
                    if (t->start <= segEnd && t->end >= segStart) {
                        if (t->end > maxEnd) maxEnd = t->end;
                    }
                }
                return {false, maxEnd};
            }
        }
        return {true, -1};
    }

    int findEarliest(int r, int p, int u, int c, int m) {
        int t = r;
        while (true) {
            auto [ok, jumpTo] = canScheduleWithJump(t, p, u, c, m);
            if (ok) return t;
            t = max(t + 1, jumpTo + 1);
        }
    }

    // 资源适配度评分：越低表示该任务越"适合"这台服务器
    double fitScore(int u, int c, int m) const {
        double ur = (double)u / G;
        double cr = (double)c / C;
        double mr = (double)m / R;
        double avg = (ur + cr + mr) / 3.0;
        // 方差小 = 三维资源使用均衡 = 减少碎片
        return (ur-avg)*(ur-avg) + (cr-avg)*(cr-avg) + (mr-avg)*(mr-avg);
    }

    // 碎片化评分：越低越好，衡量放置后剩余资源的最小比例
    // 若剩余 GPU=20%, CPU=80%, 内存=90%，则瓶颈=20%，评分=0.8（差）
    // 若剩余 GPU=50%, CPU=50%, 内存=50%，则瓶颈=50%，评分=0.5（较好）
    double fragScore(int u, int c, int m) const {
        double remG = (double)(G - u) / G;
        double remC = (double)(C - c) / C;
        double remR = (double)(R - m) / R;
        double bottleNeck = min({remG, remC, remR});
        return 1.0 - bottleNeck;  // 0=最优(资源充裕), 接近1=某个资源快耗尽
    }

    void schedule(int start, int duration, int u, int c, int m) {
        tasks.push_back({start, start + duration - 1, u, c, m});
    }
};

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int M, N;
    cin >> M >> N;

    vector<Server> servers;
    for (int i = 0; i < M; i++) {
        int G, VG, C, R;
        cin >> G >> VG >> C >> R;
        servers.emplace_back(G, VG, C, R);
    }

    vector<int> taskP(N + 1);
    struct Task { int id, r, p, g, v, c, m, w; };
    vector<Task> tasks(N);
    for (int i = 0; i < N; i++) {
        int r, p, g, v, c, m, w;
        cin >> r >> p >> g >> v >> c >> m >> w;
        tasks[i] = {i + 1, r, p, g, v, c, m, w};
        taskP[i + 1] = p;
    }

    // 按优先级排序（高优先级优先），同优先级按提交时间排序
    sort(tasks.begin(), tasks.end(), [](const Task& a, const Task& b) {
        if (a.w != b.w) return a.w > b.w;
        return a.r < b.r;
    });

    vector<tuple<int, int, int>> results(N + 1);
    vector<int> serverHorizon(M, 0); // 每台服务器的当前最大完工时间

    for (const auto& task : tasks) {
        int tid = task.id;

        int bestSrv = -1, bestStart = INT_MAX, bestU = -1;
        double bestFit = numeric_limits<double>::max();
        double bestFrag = numeric_limits<double>::max();
        int bestHorizonExt = INT_MAX;

        // 词典序选择：1) 最早开始时间（最小化E_wait）
        //           2) 最优资源适配度（最小化E_memory）
        //           3) 最小碎片化（最小化资源瓶颈）
        //           4) 最小完工延伸（最小化E_finish）
        for (int sIdx = 0; sIdx < M; sIdx++) {
            auto& srv = servers[sIdx];
            int u = srv.minGPU(task.g, task.v);
            if (!srv.canFitStatic(u, task.c, task.m)) continue;

            int start = srv.findEarliest(task.r, task.p, u, task.c, task.m);
            double fitVal = srv.fitScore(u, task.c, task.m);
            double fragVal = srv.fragScore(u, task.c, task.m);
            int horizonExt = max(0, start + task.p - serverHorizon[sIdx]);

            // 词典序比较
            bool better = false;
            if (start < bestStart) {
                better = true;
            } else if (start == bestStart) {
                if (fitVal < bestFit - 1e-12) {
                    better = true;
                } else if (fabs(fitVal - bestFit) <= 1e-12) {
                    if (fragVal < bestFrag - 1e-12) {
                        better = true;
                    } else if (fabs(fragVal - bestFrag) <= 1e-12 && horizonExt < bestHorizonExt) {
                        better = true;
                    }
                }
            }

            if (better) {
                bestSrv = sIdx;
                bestStart = start;
                bestU = u;
                bestFit = fitVal;
                bestFrag = fragVal;
                bestHorizonExt = horizonExt;
            }
        }

        // ===== 兜底 =====
        if (bestSrv == -1) {
            for (int sIdx = 0; sIdx < M; sIdx++) {
                auto& srv = servers[sIdx];
                int u = srv.minGPU(task.g, task.v);
                if (srv.canFitStatic(u, task.c, task.m)) {
                    bestSrv = sIdx;
                    bestU = u;
                    bestStart = task.r;
                    break;
                }
            }
        }

        servers[bestSrv].schedule(bestStart, task.p, bestU, task.c, task.m);
        serverHorizon[bestSrv] = max(serverHorizon[bestSrv], bestStart + task.p);
        results[tid] = {bestSrv, bestStart, bestU};
    }

    // 输出结果
    for (int tid = 1; tid <= N; tid++) {
        auto [sIdx, t, u] = results[tid];
        int F = t + taskP[tid];
        cout << tid << ' ' << (sIdx + 1) << ' ' << t << ' ' << u << ' ' << F << '\n';
    }

    return 0;
}
