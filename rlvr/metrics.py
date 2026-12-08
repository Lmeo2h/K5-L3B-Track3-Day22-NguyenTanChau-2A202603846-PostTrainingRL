"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_finite_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if type(n) is not int or type(c) is not int or type(k) is not int:
        raise ValueError("n, c, k phải là int.")
    if n < 1 or not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Yêu cầu 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b, families phải là dict.")
    if type(iters) is not int or iters < 1:
        raise ValueError("iters phải là int dương.")
    if type(seed) is not int:
        raise ValueError("seed phải là int.")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("a, b, families phải có cùng tập ID khác rỗng.")

    by_family: dict[str, list[str]] = defaultdict(list)
    for task_id in a:
        if not _is_nonempty_str(task_id):
            raise ValueError("ID phải là str khác rỗng.")
        val_a = a[task_id]
        val_b = b[task_id]
        fam = families[task_id]
        if not _is_finite_number(val_a) or not _is_finite_number(val_b):
            raise ValueError("Giá trị trong a và b phải là số hữu hạn.")
        if not _is_nonempty_str(fam):
            raise ValueError("Tên họ phải là str khác rỗng.")
        by_family[fam].append(task_id)

    family_deltas: list[list[float]] = []
    all_deltas: list[float] = []
    for fam in sorted(by_family):
        deltas = [float(a[tid]) - float(b[tid]) for tid in sorted(by_family[fam])]
        family_deltas.append(deltas)
        all_deltas.extend(deltas)

    total_n = len(all_deltas)
    point = float(sum(all_deltas) / total_n)

    rng = random.Random(seed)
    randrange = rng.randrange
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for deltas in family_deltas:
            m = len(deltas)
            for _ in range(m):
                total += deltas[randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = min(iters - 1, max(0, math.ceil(0.025 * iters) - 1))
    hi_idx = min(iters - 1, max(0, math.ceil(0.975 * iters) - 1))
    return point, float(boot_means[lo_idx]), float(boot_means[hi_idx])


def _aggregate_subset(rows: list[dict], k_list: tuple[int, ...]) -> dict:
    by_id: dict[str, list[dict]] = defaultdict(list)
    greedy_correct: list[int] = []
    formatted_sum = 0
    truncated_sum = 0
    length_sum = 0

    for row in rows:
        if row["greedy"]:
            greedy_correct.append(row["correct"])
        else:
            by_id[row["id"]].append(row)
        formatted_sum += int(row["formatted"])
        truncated_sum += int(row["truncated"])
        length_sum += row["length"]

    total_rows = len(rows)
    num_ids = len(by_id)
    metrics: dict[str, float] = {}
    for k in k_list:
        metrics[f"pass_at_{k}"] = float(
            sum(
                pass_at_k(len(samples), sum(s["correct"] for s in samples), k)
                for samples in by_id.values()
            )
            / num_ids
        )
    metrics["greedy_accuracy"] = float(sum(greedy_correct) / len(greedy_correct))
    metrics["format_rate"] = float(formatted_sum / total_rows)
    metrics["truncation_rate"] = float(truncated_sum / total_rows)
    metrics["mean_length"] = float(length_sum / total_rows)
    return metrics


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(k_list, (list, tuple)) or not k_list:
        raise ValueError("k_list phải là dãy int dương khác rỗng.")
    k_tuple = tuple(k_list)
    seen_k: set[int] = set()
    for k in k_tuple:
        if type(k) is not int or k < 1 or k in seen_k:
            raise ValueError("k_list phải gồm các int dương duy nhất.")
        seen_k.add(k)
    max_k = max(k_tuple)

    if not isinstance(rows, list):
        raise ValueError("rows phải là list dict.")
    if not rows:
        return {}

    pair_family: dict[tuple[str, str], str] = {}
    pair_samples: dict[tuple[str, str], set[int]] = defaultdict(set)
    pair_counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])  # [sampled, greedy]
    by_checkpoint: dict[str, list[dict]] = defaultdict(list)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        checkpoint = row.get("checkpoint")
        family = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(checkpoint) and _is_nonempty_str(family) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family và id phải là str khác rỗng.")
        if type(sample_idx) is not int or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted và truncated phải là bool.")
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if type(length) is not int or length < 0:
            raise ValueError("length phải là int không âm.")

        pair = (checkpoint, task_id)
        if pair in pair_family and pair_family[pair] != family:
            raise ValueError(f"Cặp {pair} thuộc nhiều hơn một họ.")
        pair_family[pair] = family

        if sample_idx in pair_samples[pair]:
            raise ValueError(f"Trùng sample_idx={sample_idx} trong cặp {pair}.")
        pair_samples[pair].add(sample_idx)

        pair_counts[pair][1 if greedy else 0] += 1
        by_checkpoint[checkpoint].append(row)

    for pair, (sampled_n, greedy_n) in pair_counts.items():
        if sampled_n < 1 or greedy_n != 1:
            raise ValueError(f"Cặp {pair} cần ít nhất 1 mẫu thường và đúng 1 greedy.")
        if max_k > sampled_n:
            raise ValueError(f"k={max_k} vượt quá số mẫu thường ({sampled_n}) của cặp {pair}.")

    result: dict[str, dict] = {}
    for checkpoint in sorted(by_checkpoint):
        cp_rows = by_checkpoint[checkpoint]
        summary = _aggregate_subset(cp_rows, k_tuple)
        by_fam: dict[str, list[dict]] = defaultdict(list)
        for row in cp_rows:
            by_fam[row["family"]].append(row)
        summary["by_family"] = {
            fam: _aggregate_subset(by_fam[fam], k_tuple) for fam in sorted(by_fam)
        }
        result[checkpoint] = summary

    return result
