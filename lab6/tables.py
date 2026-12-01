import csv

NAMES = {
    "random": "Random",
    "nn_end": "NN (end only)",
    "nn_any": "NN (any position)",
    "greedy_cycle": "Greedy cycle",
    "nn_any_regret": "NN any + 2-regret",
    "greedy_cycle_regret": "Greedy cycle + 2-regret",
    "nn_any_weighted": "NN any + weighted (1:1)",
    "greedy_cycle_weighted": "Greedy cycle + weighted (1:1)",
    "nn_any_weighted_1_2": "NN any + weighted (1:2)",
    "greedy_cycle_weighted_1_2": "Greedy cycle + weighted (1:2)",
    "nn_any_weighted_2_1": "NN any + weighted (2:1)",
    "greedy_cycle_weighted_2_1": "Greedy cycle + weighted (2:1)",
    "lm_edges_random": "Steepest LS (LM), random start",
    "lm_edges_greedy": "Steepest LS (LM), greedy start",
    "msls": "MSLS",
    "ils": "ILS",
}
INST = ["TSPA", "TSPB"]
# best construction heuristics (TSPA, TSPB), best LS, and the methods of this assignment
ORDER = ["greedy_cycle_weighted_1_2", "nn_any_weighted_2_1",
         "lm_edges_random", "lm_edges_greedy", "msls", "ils"]

res = {(r["instance"], r["method"]): r for r in csv.DictReader(open("results/results.csv"))}

print("Table 1. Objective function value: average (min - max)")
print("| Method | TSPA | TSPB |")
print("|---|---|---|")
for m in ORDER:
    cells = [f"{float(res[(i, m)]['avg']):.1f} ({res[(i, m)]['min']} - {res[(i, m)]['max']})" for i in INST]
    print(f"| {NAMES[m]} | {cells[0]} | {cells[1]} |")

print()
print("Table 2. Running time of one run [ms], average (min - max)")
print("| Method | TSPA | TSPB |")
print("|---|---|---|")
for m in ORDER:
    cells = []
    for inst in INST:
        r = res[(inst, m)]
        cells.append(f"{float(r['time_avg_ms']):.4g} ({float(r['time_min_ms']):.4g} - {float(r['time_max_ms']):.4g})")
    print(f"| {NAMES[m]} | {cells[0]} | {cells[1]} |")

print()
print("Table 3. Number of runs of basic LS in one run, average (min - max)")
print("| Method | TSPA | TSPB |")
print("|---|---|---|")
st = {(r["instance"], r["method"]): r for r in csv.DictReader(open("results/ils_stats.csv"))}
for m in ["msls", "ils"]:
    cells = [f"{float(st[(i, m)]['ls_runs_avg']):.1f} ({st[(i, m)]['ls_runs_min']} - {st[(i, m)]['ls_runs_max']})" for i in INST]
    print(f"| {NAMES[m]} | {cells[0]} | {cells[1]} |")

print()
print("Table 4. Tuning of the perturbation (5 ILS runs each): average (min - max), avg LS runs")
print("| Perturbation | TSPA | TSPB |")
print("|---|---|---|")
tun = {(r["instance"], r["perturbation"]): r for r in csv.DictReader(open("results/tuning.csv"))}
for p in [r["perturbation"] for r in csv.DictReader(open("results/tuning.csv")) if r["instance"] == "TSPA"]:
    cells = [f"{float(tun[(i, p)]['avg']):.1f} ({tun[(i, p)]['min']} - {tun[(i, p)]['max']}), "
             f"{float(tun[(i, p)]['avg_ls_runs']):.0f}" for i in INST]
    print(f"| {p} | {cells[0]} | {cells[1]} |")
