"""Normalise auditable training costs without discarding upstream computation."""


def training_costs(record):
    if isinstance(record, dict) and "costs" in record:
        return dict(record["costs"])
    if isinstance(record, dict) and "record" in record:
        return training_costs(record["record"])
    if isinstance(record, list) and record:
        return {
            "flops": sum(row["flops_total_training"] for row in record),
            "elapsed_seconds": sum(
                row.get("elapsed_seconds_including_selection", row["elapsed_seconds"])
                for row in record
            ),
            "consumer_updates": sum(row["consumer_updates"] for row in record),
            "outer_updates": len(record),
            "flops_basis": "supported PyTorch operators including exact outer backward and development selection",
        }
    raise ValueError("Missing or unrecognised source training cost record")
