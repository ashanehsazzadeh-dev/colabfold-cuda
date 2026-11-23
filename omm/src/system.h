// An exported system (omm/tools/export_system.py's flat binary): parameters, exceptions, OpenMM's reference forces.
#pragma once
#include <cstdio>
#include <cstdint>
#include <vector>
#include <string>
#include <stdexcept>

namespace omm {

struct HostSystem {
    int n = 0, nexc = 0;
    double box[3], cutoff, tol;
    std::vector<double> pos, q, sig, eps;              // pos: n*3
    std::vector<int> ei, ej;
    std::vector<double> eqq, esig, eeps;
    std::vector<double> ref_force; double ref_energy = 0;

    static HostSystem load(const std::string& path) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open " + path);
        HostSystem s; int32_t h[3];
        auto rd = [&](void* p, size_t sz, size_t cnt) { if (fread(p, sz, cnt, f) != cnt) throw std::runtime_error("short read: " + path); };
        rd(h, 4, 3);
        if (h[0] != 0x4f4d4d31) throw std::runtime_error(path + " is not an omm system (magic)");
        s.n = h[1]; s.nexc = h[2];
        double hd[5]; rd(hd, 8, 5);
        s.box[0] = hd[0]; s.box[1] = hd[1]; s.box[2] = hd[2]; s.cutoff = hd[3]; s.tol = hd[4];
        auto vec = [&](std::vector<double>& v, size_t cnt) { v.resize(cnt); rd(v.data(), 8, cnt); };
        vec(s.pos, 3 * (size_t)s.n); vec(s.q, s.n); vec(s.sig, s.n); vec(s.eps, s.n);
        s.ei.resize(s.nexc); s.ej.resize(s.nexc); rd(s.ei.data(), 4, s.nexc); rd(s.ej.data(), 4, s.nexc);
        vec(s.eqq, s.nexc); vec(s.esig, s.nexc); vec(s.eeps, s.nexc);
        vec(s.ref_force, 3 * (size_t)s.n); rd(&s.ref_energy, 8, 1);
        fclose(f);
        return s;
    }
};

}  // namespace omm
