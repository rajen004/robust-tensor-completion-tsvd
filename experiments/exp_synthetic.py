from loaders.loader_synthetic import generate_low_rank_tensor
from run_all import run_single_experiment

# Exact recovery test
L_true = generate_low_rank_tensor(20, 20, 16, rank=5)

res = run_single_experiment(L_true, 0.7, 0.1)

print("PSNR:", res['psnr'])

if res['psnr'] > 50:
    print("✅ Exact recovery SUCCESS")
else:
    print("❌ Something wrong")