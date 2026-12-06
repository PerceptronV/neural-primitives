"""Train the released or local three-change NLI on the eight-slot composition corpus."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.nli_paper_control.data import checksum, verify
from experiments.nli_paper_control.run import atomic_save
from language_regularisation.common.provenance import write_json
from language_regularisation.experiments.io import new_run

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "runs/nli-author-source-20261205"
REVISION = "2edac827b21bfa02513bc9445aa3eba76dddf9cc"
BASE = ROOT / "runs/nli-composition-training-20261205-v1/dataset"
PAIRS = ROOT / "runs/nli-composition-lab-20261205-v1/pairs"
PAIRS_DIGEST = "ced7f9cfcc610c7f01f25fc1b7d3b8765596ad92fad764b13ce990ea0406ba1a"
BASE_DIGEST = "4e2cff01bea8346f502f49405e7bd0c0508973488245f79c7f257b0d0e5b7308"
ARCH = dict(seq_len=20, alphabet_size=100, program_len=8, vocab_size=512, d_model=128,
            n_heads=8, d_ff=512, n_encoder_layers=2, n_decoder_layers=2, pos_enc="sine")


def bind_release():
    revision = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError("Unexpected author-lab revision")
    names = ("src/models/nli.py", "src/models/common.py", "src/models/losses.py",
             "src/train/common.py", "src/common/setup.py", "src/train/train_nli.py")
    digests = {}
    for name in names:
        expected = subprocess.check_output(["git", "-C", str(UPSTREAM), "show", f"{REVISION}:{name}"])
        digests[name] = checksum(UPSTREAM / name)
        if hashlib.sha256(expected).hexdigest() != digests[name]:
            raise ValueError(f"Release file changed: {name}")
    sys.path.insert(0, str(UPSTREAM))
    from src.models.nli import NLI
    from src.models.losses import recon_loss, token_reuse_loss
    from src.train.common import CustomizedLRScheduler, anneal_temperature
    from src.common.setup import set_determinism
    if Path(sys.modules[NLI.__module__].__file__).resolve() != UPSTREAM / "src/models/nli.py":
        raise ValueError("Imported an unrelated NLI")
    return digests, NLI, recon_loss, token_reuse_loss, CustomizedLRScheduler, anneal_temperature, set_determinism


def partition(base, pairs, name, device):
    result = []
    for role in ("x", "y"):
        values = np.load(base / f"{name}.{role}.npy", mmap_mode="r")
        extra = np.load(pairs / f"{name}.{role}.npy", mmap_mode="r")
        n = len(values)
        training = name.startswith("train_")
        if (values.shape != (n, 4 if training else 6, 20) or extra.shape != (n, 20)
                or values.dtype != np.uint8 or extra.dtype != np.uint8):
            raise ValueError(f"Unexpected {name} pair shapes or dtypes")
        supports = values[:, :4] if training else np.concatenate((values[:, :3], extra[:, None]), axis=1)
        queries = extra[:, None] if training else values[:, 3:]
        result.extend(torch.from_numpy(a.copy()).to(device) for a in (supports, queries))
    return tuple(result)  # support x, query x, support y, query y (all raw integer digits)


def function_groups(base, split):
    catalogue = json.loads((base / "functions.evaluator.json").read_text())
    names = []
    for entry in catalogue:
        permutation, increment = json.loads(entry["canonical_source"])
        if increment == 0:
            names.append("reorder_only")
        elif permutation == list(range(len(permutation))):
            names.append("add_only")
        else:
            names.append("reorder_and_add")
    return np.asarray(names)[np.load(base / f"{split}.evaluator.npy")]


@torch.inference_mode()
def evaluate(model, arrays, limit=None, groups=None):
    sx, qx, sy, qy = arrays
    n = len(sx) if limit is None else min(limit, len(sx))
    counts = {"relaxed": [0, 0], "hard": [0, 0]}
    grouped = {mode: {} for mode in counts}
    if groups is not None and len(groups) != len(sx):
        raise ValueError("Group labels must match evaluation specifications")
    model.eval()
    for start in range(0, n, 64):
        sl = slice(start, min(n, start + 64))
        z, _ = model.encode(sx[sl].long(), sy[sl].long(), tau_e=None)
        x, y = qx[sl].long(), qy[sl].long()
        batch, n_queries, length = x.shape
        hard = torch.nn.functional.one_hot(z.argmax(-1), z.shape[-1]).float()
        for mode, program in (("relaxed", z), ("hard", hard)):
            pi = model.interpret(x.flatten(0, 1), program.repeat_interleave(n_queries, 0), tau_d=None)
            ok = pi.argmax(-1).reshape(batch, n_queries, length).eq(y).all(-1)
            counts[mode][0] += int(ok.sum())
            counts[mode][1] += int(ok.all(-1).sum())
            if groups is not None:
                exact = ok.sum(-1).cpu().numpy()
                for group in np.unique(groups[sl]):
                    mask = groups[sl] == group
                    cell = grouped[mode].setdefault(str(group), [0, 0])
                    cell[0] += int(exact[mask].sum())
                    cell[1] += int(mask.sum()) * n_queries
    model.train()
    result = {mode: dict(correct_query_lists=c, query_lists=n * qx.shape[1],
                       correct_all_queries=s, specifications=n, exact=c / (n * qx.shape[1]))
            for mode, (c, s) in counts.items()}
    if groups is not None:
        for mode, cells in grouped.items():
            result[mode]["by_function"] = {
                name: dict(correct_query_lists=c, query_lists=total) for name, (c, total) in cells.items()
            }
    return result


def recipe(smoke, eager, g_end=.1, d_end=.5, *, architecture="author", seed=0):
    config = dict(architecture=ARCH, seed=seed, steps=2 if smoke else 200_000,
                batch_size=4 if smoke else 512, production_anneal_steps=200_000,
                schedule="linear", g_start=8., g_end=g_end, d_start=2., d_end=d_end,
                override="User-selected interpreter endpoint 0.5; release default 0.1",
                lr=.001, lr_min=0., lr_shape="cosine", reuse_weight=1e-5, clip=1.,
                optimizer="Adam", training_precision="bf16 autocast, fp32 model heads",
                compiled=not smoke and not eager, smoke=smoke,
                checkpoint_every=1 if smoke else 1000, validation_every=1 if smoke else 2000,
                validation_specs=8 if smoke else 512, train_pairs="4 supports + 1 query",
                eval_pairs="4 supports + 3 queries", sampler="repeat first shuffled drop-last batches")
    if architecture in ("local-11010", "local-prenorm"):
        config.update(implementation=architecture, value_embeddings="independent",
                      pad_id=0, observation_vocab=ARCH["alphabet_size"] + 1,
                      changes=["instruction before D attention", "G pre-head LayerNorm",
                               "lab-style G example encoder"], interpreter_init="original local")
    elif architecture != "author":
        raise ValueError(f"Unknown NLI architecture: {architecture}")
    return config


def local_model_sources():
    names = ("experiments/nli_paper_control/composed_local.py", "experiments/nli_paper_control/model.py",
             "src/language_regularisation/common/interfaces.py", "src/language_regularisation/models/symbolic/config.py",
             "src/language_regularisation/models/symbolic/nli/producer.py")
    shared = "src/language_regularisation/models/symbolic/shared"
    return {name: checksum(ROOT / name) for name in
            (*names, *(f"{shared}/{item}.py" for item in ("attention", "channel", "consumers", "producer")))}


def recovery_matches(saved, current):
    if saved == current:
        return True
    # Both historical wrappers used the same author training loop. The second
    # wrapper also supported local-11010, whose source files must still match.
    original = "9b5283d939f33d93f24f695ed67de7daad821ddb4fac5d6fbd02f75bb94a4435"
    three_change = "b4995a6cd7f8839f856c9035bb9920142d95d262664451e634b1d3f9c07936d1"
    config = current["config"]
    archived = {three_change} if config.get("implementation") != "local-prenorm" else set()
    if "implementation" not in config and config["seed"] == 0:
        archived.add(original)
    return (saved.get("script_sha256") in archived
            and saved == dict(current, script_sha256=saved["script_sha256"]))


def run(args, out):
    source, NLI, recon, reuse, Scheduler, anneal, determinism = bind_release()
    config = recipe(args.smoke, args.eager, args.g_end, args.d_end,
                    architecture=args.architecture, seed=args.seed)
    model_options = {}
    if args.architecture == "local-prenorm":
        model_options = dict(d_value_std=args.d_value_std, d_instruction_std=args.d_instruction_std)
        config.update(model_options, interpreter_norm="pre", interpreter_init="scaled local draws")
    elif (args.d_value_std, args.d_instruction_std) != (0.02, 0.02):
        raise ValueError("Scale controls apply only to local-prenorm")
    device = torch.device(args.device)
    if device.type != "cuda" and not args.smoke:
        raise ValueError("Full production training requires CUDA")
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    determinism(config["seed"])
    torch.set_num_threads(2)
    np.random.seed(config["seed"])
    base = args.base.resolve()
    pairs = args.pairs.resolve()
    if checksum(base / "manifest.json") != BASE_DIGEST:
        raise ValueError("Composition base manifest binding failed")
    recorded = verify(base)
    if checksum(pairs / "manifest.json") != PAIRS_DIGEST:
        raise ValueError("Augmentation manifest binding failed")
    side = json.loads((pairs / "manifest.json").read_text())
    if side["status"] != "complete" or side["base_manifest_sha256"] != BASE_DIGEST:
        raise ValueError("Unsealed or foreign extra-pair corpus")
    required = {f"{part}.{role}.npy" for part in recorded["counts"] for role in ("x", "y")}
    if not required <= side["checksums"].keys():
        raise ValueError("Missing checksummed extra pairs")
    for name in required:
        if checksum(pairs / name) != side["checksums"][name]:
            raise ValueError(f"Extra-pair checksum mismatch for {name}")
    bindings = dict(base_sha256=BASE_DIGEST, pairs_sha256=checksum(pairs / "manifest.json"),
                    release_commit=REVISION, release_sources=source, script_sha256=checksum(__file__),
                    torch=str(torch.__version__), cuda=torch.version.cuda, config=config)
    if args.architecture in ("local-11010", "local-prenorm"):
        from experiments.nli_paper_control.composed_local import LocalCompositionNLI
        NLI = LocalCompositionNLI
        bindings["local_model_sources"] = local_model_sources()
        if args.architecture == "local-prenorm":
            from experiments.nli_paper_control.composed_prenorm import PreNormCompositionNLI
            NLI = PreNormCompositionNLI
            name = "experiments/nli_paper_control/composed_prenorm.py"
            bindings["local_model_sources"][name] = checksum(ROOT / name)
        torch.backends.mha.set_fastpath_enabled(False)
    write_json(out / "request.json", dict(bindings=bindings, base=base, pairs=pairs,
                                         architecture=args.architecture, resume=args.resume, host=os.uname().nodename, pid=os.getpid(),
                                         cwd=os.getcwd(), device=str(device), gpu=os.getenv("CUDA_VISIBLE_DEVICES")))
    model = NLI(**ARCH, **model_options).to(device)
    forward = torch.compile(model, dynamic=False) if config["compiled"] else model
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"])
    sched = Scheduler(opt, "cosine", 0, config["production_anneal_steps"], config["lr_min"])
    fit, outer = (partition(base, pairs, name, device) for name in ("train_fit", "train_outer_query"))
    pool = [torch.cat((a, b)) for a, b in zip(fit, outer, strict=True)]
    del fit, outer
    val = partition(base, pairs, "val_id", device)
    score_groups = args.architecture == "local-prenorm"
    val_groups = function_groups(base, "val_id") if score_groups else None
    # Generate the shuffled index sequence through the actual DataLoader so the
    # original shuffle and dropped tail are reproduced without caching tensor batches.
    size, batch = len(pool[0]), config["batch_size"]
    if args.smoke:
        order = torch.randperm(size)[:batch * config["steps"]].to(device)
    else:
        loader = torch.utils.data.DataLoader(range(size), batch_size=batch, shuffle=True, drop_last=True)
        order = torch.cat(list(loader)).to(device)
    n_batches = len(order) // batch
    started = 0
    elapsed = 0.
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        if not recovery_matches(state["bindings"], bindings):
            raise ValueError("Resume has different model, sources, schedule or corpus")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        order = state["order"].to(device)
        if order.numel() != n_batches * batch:
            raise ValueError("Recovered cycle length differs")
        started, elapsed = state["update"], state["wall_seconds"]
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
    stamp = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    progress = dict(status="training", update=started, pid=os.getpid(), budget=config["steps"])
    write_json(out / "status.json", progress)
    print(f"Entering training at update {started + 1}. First compiled forward/backward includes warm-up.", flush=True)
    for step in range(started + 1, config["steps"] + 1):
        offset = ((step - 1) % n_batches) * batch
        idx = order[offset:offset+batch]
        sx, qx, sy, qy = (array[idx].long() for array in pool)
        horizon = config["production_anneal_steps"]
        tg = anneal("linear", step, config["g_start"], config["g_end"], horizon, horizon)
        td = anneal("linear", step, config["d_start"], config["d_end"], horizon, horizon)
        lr = opt.param_groups[0]["lr"]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            pi, _, logits = forward(sx, sy, qx[:, 0], torch.tensor(tg, device=device),
                                   torch.tensor(td, device=device))
            nll = recon(pi, qy[:, 0])
            reg = reuse(logits.softmax(-1))
            loss = nll + config["reuse_weight"] * reg
        opt.zero_grad()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip"], error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step == 1 or step % 100 == 0 or step == config["steps"]:
            progress.update(update=step, training_loss=float(loss.detach()), nll=float(nll.detach()),
                            reuse=float(reg.detach()), gradient_norm=float(grad), lr=lr,
                            g_temperature=tg, d_temperature=td, wall_seconds=elapsed+time.monotonic()-stamp,
                            peak_gpu_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type == "cuda" else None)
            write_json(out / "status.json", progress)
            with (out / "progress.jsonl").open("a") as stream:
                stream.write(json.dumps(progress, allow_nan=False) + "\n")
            print(json.dumps(progress), flush=True)
        if step % config["validation_every"] == 0 or step == config["steps"]:
            write_json(out / f"val-{step:06d}.json", evaluate(model, val, config["validation_specs"], val_groups))
        if step % config["checkpoint_every"] == 0 or step == config["steps"]:
            recovery = dict(bindings=bindings, model=model.state_dict(), optimizer=opt.state_dict(),
                            scheduler=sched.state_dict(), order=order.cpu(), update=step,
                            wall_seconds=elapsed+time.monotonic()-stamp,
                            python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
            atomic_save(recovery, out / "recovery.pt")
            if step % 10_000 == 0 or step == config["steps"]:
                atomic_save(dict(bindings=bindings, model=model.state_dict(), update=step), out / f"model-{step:06d}.pt")
    final = {}
    for name in ("val_id", "test_id", "test_ood"):
        arrays = val if name == "val_id" else partition(base, pairs, name, device)
        groups = function_groups(base, name) if score_groups else None
        final[name] = evaluate(model, arrays, 8 if args.smoke else None, groups)
    write_json(out / "final-evaluation.json", final)
    write_json(out / "status.json", dict(status="complete", update=config["steps"], pid=os.getpid(),
                                         wall_seconds=elapsed+time.monotonic()-stamp, final=final))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--pairs", type=Path, default=PAIRS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--architecture", choices=("author", "local-11010", "local-prenorm"), default="author")
    parser.add_argument("--d-value-std", type=float, default=0.02)
    parser.add_argument("--d-instruction-std", type=float, default=0.02)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--g-end", type=float, choices=[.1], default=.1)
    parser.add_argument("--d-end", type=float, choices=[.5], default=.5)
    parser.add_argument("--resume", type=Path, help="Recover a matching checkpoint into a new output directory")
    parser.add_argument("--smoke", action="store_true", help="Two eager updates, batch four, bounded evaluation")
    parser.add_argument("--eager", action="store_true", help="Explicitly disable compilation")
    args = parser.parse_args()
    out = new_run(args.output.resolve())
    write_json(out / "status.json", dict(status="initialising", pid=os.getpid()))
    try:
        run(args, out)
    except BaseException as error:
        previous = json.loads((out / "status.json").read_text())
        write_json(out / "status.json", dict(**{k:v for k,v in previous.items() if k != "status"},
                                             status="failed", failure=repr(error)))
        raise


if __name__ == "__main__":
    main()
