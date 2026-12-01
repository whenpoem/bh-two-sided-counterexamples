import json, time
import test_bhfdr as T
if __name__ == "__main__":
    t = time.time()
    r4 = T.test_mvn(4, T.mvn_points(4), 1e-8, 20)
    ok = all(x["max_cell_diff"] < 1e-6 and abs(x["sum_cells_mvn"] - 1) < 1e-6 for x in r4)
    with open("results/test_mvn4.json", "w", encoding="utf-8") as f:
        json.dump(dict(rows=r4, passed=bool(ok), sec=time.time() - t), f, indent=1)
    print(json.dumps(r4, indent=1), ok)
