"""Run the source-bound streaming NLI pilot. Each output directory is exclusive."""

import argparse
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import torch

from experiments.brainfuck_nli.data import batch
from experiments.brainfuck_nli.halted import HaltedInterpreter
from experiments.brainfuck_nli.model import NeuralInterpreter, stream_loss, stream_targets


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def decoded_rows(model, cfg, x, y):
    if cfg.get("readout") == "after_halt":
        predictions, steps, eos = model.predict(x, y)
        for pred, step, ended in zip(predictions, steps, eos):
            yield pred, bool(step), step or model.horizon, {"eos": ended}
    else:
        emit, halt = model(x, y, hard=True)
        for actions, stops in zip(emit.argmax(-1).tolist(), (halt >= 0).tolist()):
            stopped = any(stops)
            steps = stops.index(True) + 1 if stopped else len(stops)
            yield [a for a in actions[:steps] if a != emit.shape[-1] - 1], stopped, steps, {}


def evaluate(model, cfg, device, path):
    model.eval()
    counts = {"total": 0, "correct": 0, "empty": 0, "correct_empty": 0, "timeouts": 0, "steps": 0}
    bit_mode = cfg.get("emission_unit", "byte") == "bit"
    if cfg.get("readout") == "after_halt":
        counts.update(missing_eos_after_halt=0, correct_byte_length=0)
    if bit_mode:
        counts.update(matching_bits=0, compared_positions=0, correct_bit_length=0, partial_bytes=0)
    with torch.no_grad(), path.open("x") as f:
        for i in range(cfg["validation_tasks"] // cfg["batch"]):
            x, y, ledger = batch(cfg, "validation", i, device)
            for j, (result, target) in enumerate(
                zip(decoded_rows(model, cfg, x, y), y.flatten(0, 1).tolist())
            ):
                pred, stopped, steps, details = result
                truth = [a - 1 for a in target if a]
                if "eos" in details:
                    counts["missing_eos_after_halt"] += stopped and not details["eos"]
                    counts["correct_byte_length"] += len(pred) == len(truth)
                if bit_mode:
                    bits = pred
                    expected_bits = [int(b) for value in truth for b in f"{value:08b}"]
                    full_bytes, remainder = divmod(len(bits), 8)
                    pred = [
                        int("".join(map(str, bits[k * 8 : k * 8 + 8])), 2)
                        for k in range(full_bytes)
                    ]
                    details = {"predicted_bits": bits, "trailing_bit_count": remainder}
                    counts["matching_bits"] += sum(a == b for a, b in zip(bits, expected_bits))
                    counts["compared_positions"] += max(len(bits), len(expected_bits))
                    counts["correct_bit_length"] += len(bits) == len(expected_bits)
                    counts["partial_bytes"] += remainder != 0
                correct = (
                    stopped
                    and details.get("eos", True)
                    and pred == truth
                    and not details.get("trailing_bit_count")
                )
                counts["total"] += 1
                counts["empty"] += not truth
                counts["correct_empty"] += correct and not truth
                counts["correct"] += correct
                counts["timeouts"] += not stopped
                counts["steps"] += steps
                f.write(
                    json.dumps(
                        {
                            "batch": i,
                            "task": j // 4,
                            "fold": j % 4,
                            "source": ledger[j // 4]["source"],
                            "execution": ledger[j // 4]["execution"][j % 4],
                            "expected": truth,
                            "predicted": pred,
                            "steps": steps,
                            "halted": stopped,
                            "correct": correct,
                            **details,
                        }
                    )
                    + "\n"
                )
    model.train()
    return counts


def run(config, output, smoke, device, bank=None):
    cfg = json.loads(config.read_text())
    output.mkdir(parents=True, exist_ok=False)
    if bank is not None:
        payload = bank.read_bytes()
        frozen = output / "programs.json"
        frozen.write_bytes(payload)
        cfg["program_bank"] = str(frozen.resolve())
        cfg["program_bank_sha256"] = hashlib.sha256(payload).hexdigest()
        from experiments.brainfuck_nli.data import program_bank

        partitions = program_bank(cfg["program_bank"], cfg["program_bank_sha256"])
        if len(partitions["validation"]) < cfg["validation_tasks"]:
            raise ValueError("Validation requires distinct held-out bank programs for every task")
    if not (
        (cfg.get("readout") == "after_halt" or cfg["output_limit"] <= cfg["steps"])
        and max(cfg["output_limit"], cfg["input_length"]) <= cfg["state_length"]
        and cfg["validation_tasks"] % cfg["batch"] == 0
    ):
        raise ValueError("Incompatible execution, observation or evaluation limits")
    root = Path(__file__).resolve().parents[2]
    files = [
        *root.glob("experiments/brainfuck_nli/*.py"),
        root / "experiments/self_play/executor.py",
        root / "experiments/nli_paper_control/model.py",
        *root.glob("src/language_regularisation/**/*.py"),
    ]
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    write(
        output / "request.json",
        {
            "config": cfg,
            "source": hashes,
            "smoke": smoke,
            "device": device,
            "torch": torch.__version__,
            "pid": os.getpid(),
        },
    )
    budget = 2 if smoke else cfg["updates"]
    completed = 0
    try:
        torch.set_num_threads(2)
        torch.manual_seed(cfg["seed"])
        terminal = cfg.get("readout") == "after_halt"
        model = (HaltedInterpreter(cfg) if terminal else NeuralInterpreter(cfg)).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
        with (
            (output / "metrics.jsonl").open("x", buffering=1) as metrics,
            (output / "episodes.jsonl").open("x", buffering=1) as episodes,
        ):
            for update in range(1, budget + 1):
                tau = cfg["temperature_start"] * (
                    cfg["temperature_end"] / cfg["temperature_start"]
                ) ** ((update - 1) / (cfg["updates"] - 1))
                model.generator.config = replace(model.generator.config, temperature=tau)
                x, y, ledger = batch(cfg, "train", update, device)
                episodes.write(json.dumps({"update": update, "programs": ledger}) + "\n")
                opt.zero_grad(set_to_none=True)
                target = y.flatten(0, 1)
                if terminal:
                    loss, nll, expected = model(x, y, cfg["step_cost"])
                else:
                    emit, halt = model(x, y)
                    symbols, lengths = stream_targets(target, cfg.get("emission_unit", "byte"))
                    if (lengths > cfg["steps"]).any():
                        raise ValueError("Reference stream exceeds recurrent horizon")
                    loss, nll, expected = stream_loss(
                        emit, halt, symbols, lengths, cfg["step_cost"]
                    )
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg["clip"], error_if_nonfinite=True
                )
                opt.step()
                completed = update
                row = {
                    "update": update,
                    "temperature": tau,
                    "loss": float(loss.detach()),
                    "nll": float(nll.detach().mean()),
                    "expected_steps": float(expected.detach().mean()),
                    "grad_norm": float(norm),
                    "empty": int((target == 0).all(1).sum()),
                    "peak_cuda_bytes": torch.cuda.max_memory_allocated(device),
                }
                metrics.write(json.dumps(row, allow_nan=False) + "\n")
                if update == 1 or update % 10 == 0:
                    write(output / "status.json", dict(status="training", **row))
                if update == budget or update % cfg["validation_interval"] == 0:
                    tmp = output / "checkpoint.tmp"
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "optimiser": opt.state_dict(),
                            "update": update,
                            "temperature": tau,
                            "cpu_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state(device),
                            "config": cfg,
                        },
                        tmp,
                    )
                    tmp.replace(output / "checkpoint.pt")
                    scores = evaluate(model, cfg, device, output / f"validation-{update}.jsonl")
                    write(output / f"scores-{update}.json", scores)
        write(
            output / "status.json",
            {"status": "complete", "completed": completed, "last": row, "scores": scores},
        )
    except BaseException as error:
        write(
            output / "status.json",
            {"status": "failed", "completed": completed, "error": repr(error)},
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--program-bank", type=Path)
    args = parser.parse_args()
    run(args.config, args.output, args.smoke, args.device, args.program_bank)
