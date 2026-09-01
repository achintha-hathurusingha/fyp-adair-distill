"""Hash the full quota sequence so the default path is verified, not asserted."""
import sys, hashlib, json
sys.path.insert(0, ".")
from src.data.sampler import BalancedTaskBatchSampler as S
R = {"denoise": range(0, 1000), "derain": range(1000, 2000), "dehaze": range(2000, 3000)}
def seq(**kw):
    s = S(R, 16, num_batches=500, base_seed=0, **kw)
    return hashlib.sha256(json.dumps(
        [s.quotas(b) for b in range(500)], sort_keys=True).encode()).hexdigest()[:16]
print("default quota-sequence sha256:", seq())
try:
    w = seq(task_weights={"denoise": 1, "derain": 2, "dehaze": 1})
    s = S(R, 16, num_batches=10, base_seed=0,
          task_weights={"denoise": 1, "derain": 2, "dehaze": 1})
    q = s.quotas(0)
    print("weighted 1:2:1 quota-sequence sha256:", w)
    print("  batch 0 quotas:", q, " sum", sum(q.values()))
    print("  derain share:", f"{q['derain']/16:.0%}")
except Exception as e:
    print("weighted path:", type(e).__name__, e)
