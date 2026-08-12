import json

# --- Pricing assumptions (state clearly in README) ---
# Self-hosted: cloud VPS $/mo by size tier
# Managed: published pod-based pricing tiers, RAM-resident index requirement

SELF_HOSTED_TIERS = {
    100_000: 25,     # 2 vCPU / 4GB VPS
    1_000_000: 70,   # 4 vCPU / 16GB VPS
    10_000_000: 350, # 16 vCPU / 64GB dedicated + disk-backed index w/ quantization
}

MANAGED_TIERS = {
    100_000: 70,
    1_000_000: 300,
    10_000_000: 2400,
}


def build_cost_table():
    rows = []
    for scale in [100_000, 1_000_000, 10_000_000]:
        self_cost = SELF_HOSTED_TIERS[scale]
        managed_cost = MANAGED_TIERS[scale]
        savings_pct = round((1 - self_cost / managed_cost) * 100, 1)
        rows.append({
            "vectors": scale,
            "self_hosted_usd_per_mo": self_cost,
            "managed_usd_per_mo": managed_cost,
            "savings_pct": savings_pct,
        })

    with open("eval/results/cost_comparison.json", "w") as f:
        json.dump(rows, f, indent=2)

    for r in rows:
        print(f"{r['vectors']:>10,} vectors | self: ${r['self_hosted_usd_per_mo']:>5} "
              f"| managed: ${r['managed_usd_per_mo']:>6} | savings: {r['savings_pct']}%")


if __name__ == "__main__":
    build_cost_table()