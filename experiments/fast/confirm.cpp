// SPDX-License-Identifier: MIT
// The independent implementation experiment uses the frozen single-frame kernel.
#include "grid.cpp"

extern "C" {
// Offline throughput measurement is not a per-frame service estimate. This
// wrapper returns all causal decisions in a single call for Monte Carlo tests.
// The loop accesses only the current record and the preceding filter state.
int trial(void *state, const int32_t *samples, const int32_t *ranges,
          int count, const double *rule, double *output) {
    auto &f = *static_cast<Filter *>(state);
    if (!f.witness || count < 1 || count > 10000 || f.slot != 0)
        return -1;
    const double scale = rule[0], bet = rule[1], boundary = rule[2], cap = rule[3],
                 headroom = rule[4], jump = rule[5];
    int previous = -1;
    double value = 0;
    bool reported = false;
    for (int i = 0; i < count; ++i) {
        const int32_t *raw = samples + i * Max;
        double *row = output + i * 10;
        double proposal[5] = {};
        const int code = f.update(raw, ranges + i * Z, proposal);
        if (code < 0)
            return -(i + 1);
        double support = 0;
        if (previous >= 0) {
            // Rebuild only the row-centred late measurements, since verify()
            // recomputes the column projection on each restricted array.
            const int width = B - f.gate;
            double centered[Max];
            for (int j = 0; j < Z; ++j) {
                double avg = 0;
                for (int k = 0; k < width; ++k) {
                    const int idx = j * B + f.gate + k;
                    avg += (centered[j * width + k] = raw[idx] - f.background[idx]);
                }
                for (int k = 0; k < width; ++k)
                    centered[j * width + k] -= avg / width;
            }
            support = f.verify(centered, previous);
            const double diff = std::min(cap, bet * support / scale - .5 * bet * bet);
            value = std::clamp(value + diff, 0., boundary + headroom);
        } else {
            value = 0;
        }
        int next = -1;
        if (f.q >= .5) {
            next = int(std::max_element(f.p.begin(), f.p.end()) - f.p.begin());
            if (previous >= 0 &&
                std::hypot(f.grid[2 * next] - f.grid[2 * previous],
                           f.grid[2 * next + 1] - f.grid[2 * previous + 1]) > jump)
                value = 0;
        } else {
            value = 0;
        }

        int strict = code;
        if (code == 1) {
            if (value >= boundary && previous >= 0 &&
                std::hypot(f.grid[2 * previous] - proposal[0],
                           f.grid[2 * previous + 1] - proposal[1]) <= jump)
                reported = true;
            else
                strict = reported ? 3 : 0;
        } else if (code == 3 && !reported) {
            strict = 0;
        }
        if (!f.published)
            reported = false;
        row[0] = code;
        row[1] = strict;
        row[2] = proposal[0];
        row[3] = proposal[1];
        row[4] = proposal[2];
        row[5] = value;
        row[6] = support;
        row[7] = previous;
        row[8] = f.q;
        row[9] = proposal[4];
        previous = next;
    }
    return count;
}
}
