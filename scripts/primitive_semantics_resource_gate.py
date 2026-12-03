"""Conservative timing gate for the single optional full-budget noise intervention."""
import argparse
import datetime
import json
import subprocess
import time
from pathlib import Path

from experiments.nli_paper_control.data import checksum
from language_regularisation.common.provenance import write_json

ROOT = Path(__file__).resolve().parents[1]
DEADLINE = datetime.datetime(2026, 12, 3, 11, 30, tzinfo=datetime.UTC).timestamp()


def timing(relative):
    path = ROOT / relative
    cfg = json.loads((path / 'config.json').read_text())
    costs = json.loads((path / 'training.json').read_text())['costs']
    progress = [json.loads(line) for line in (path / 'progress.jsonl').read_text().splitlines()]
    last = progress[-1]
    launch = json.loads((path / 'launch.json').read_text())['launched_unix']
    total = (path / 'exit.json').stat().st_mtime - launch
    return {
        'path': str(path), 'updates': costs['updates'], 'training_seconds': costs['training_seconds'],
        'validation_seconds': costs['validation_seconds'], 'validation_interval': cfg['validation_interval'],
        'initial_plus_periodic_validation_count': costs['updates'] // cfg['validation_interval'] + 1,
        'recovery_write_interval': cfg['validation_interval'], 'retained_recovery_interval': cfg.get('checkpoint_interval', 10000),
        'last_progress_loop_nontraining_seconds': last['invocation_seconds'] - last['training_seconds'] - last.get('diagnostic_seconds', 0),
        'mtime_launch_to_exit_seconds': total,
        'mtime_total_nontraining_seconds': total - costs['training_seconds'],
        'mtime_initialisation_and_initial_validation_seconds': (path / 'initial-validation.json').stat().st_mtime - launch,
        'mtime_final_checkpoint_to_complete_seconds': (path / 'status.json').stat().st_mtime - (path / 'checkpoint.pt').stat().st_mtime,
        'final10k_training_updates_per_second': (last['update'] - progress[-101]['update']) / (last['training_seconds'] - progress[-101]['training_seconds']),
        'source_files_sha256': {name: checksum(path / name) for name in ['config.json', 'training.json', 'progress.jsonl', 'launch.json', 'exit.json']},
        'timing_limit': 'Training/loop/validation timings use saved monotonic ledgers. Startup and terminal components are inferred from retained filesystem mtimes and launch metadata.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = {
        'historical_baseline': timing('runs/nli-4x16-temp05-20261115-v5/training'),
        'today_shared_4x512_reference': timing('runs/primitive-semantics-seed1-20261203-v1'),
        'updates': 100000, 'training_time_multiplier': 1.05, 'fixed_overhead_and_audit_seconds': 300,
        'deadline_utc': '2026-12-03T11:30:00+00:00',
        'rule': 'launch_time + 1.05*100000/steady_updates_per_second + 300 seconds <= deadline; GPU0 must be idle. No shorter budget, threshold change or sweep.',
        'source_sha256': checksum(__file__), 'full_training_launched': False,
        'status': 'prepared_waiting_for_explicit_gpu0_idle_confirmation'}
    if args.preflight:
        preflight = json.loads((args.preflight / 'summary.json').read_text())
        config = json.loads((args.preflight / 'config.json').read_text())
        rate = preflight['steady_updates_per_second']
        assert rate > 0 and preflight['updates'] == 100
        now = time.time()
        duration = 1.05 * 100000 / rate + 300
        processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory', '--format=csv,noheader'], text=True)
        gpu0_rows = [line for line in processes.splitlines() if line.startswith(config['gpu_uuid'])]
        idle = not gpu0_rows
        passes = now + duration <= DEADLINE and idle
        result.update(status='passes_gate_pending_launch' if passes else 'failed_full_run_unlaunched',
                      preflight=str(args.preflight), preflight_summary_sha256=checksum(args.preflight / 'summary.json'),
                      gate_time_utc=datetime.datetime.fromtimestamp(now, datetime.UTC).isoformat(),
                      steady_updates_per_second=rate, projected_total_seconds=duration,
                      projected_finish_utc=datetime.datetime.fromtimestamp(now + duration, datetime.UTC).isoformat(),
                      minimum_rate_for_deadline=105000 / (DEADLINE - now - 300) if DEADLINE - now > 300 else None,
                      gpu0_idle=idle, gpu0_processes=gpu0_rows, passes=passes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ['historical_baseline', 'today_shared_4x512_reference']}))


if __name__ == '__main__':
    main()
