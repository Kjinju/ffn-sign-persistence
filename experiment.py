"""Run the fixed KorQuAD next-character experiment from the command line."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import tempfile

from filelock import FileLock
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ffn_data import PAD, WindowDataset, load_metadata, prepare_data
from ffn_model import (
    BILINEAR_VARIANTS, BILINEAR_WIDTH, FOLLOWUP_VARIANTS, TRANSFER_RATE,
    DecoderLM, build_matched_models, preflight,
)
from ffn_report import write_bilinear_report, write_followup_report, write_report


SEEDS = (11, 22, 33)
MODELS = ('A', 'B', 'C')
CONTROLS = ('B', 'C')
EPOCHS = 3
BATCH_SIZE = 32
LR = 0.0003
DECAY = 0.01
BETAS = (0.9, 0.999)
EPS = 1e-8
MAX_NORM = 1.0


@contextmanager
def atomic_output(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + '.', suffix='.tmp')
    os.close(descriptor)
    try:
        yield Path(name)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def save_json(path, payload):
    with atomic_output(path) as tmp:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_checkpoint(path, state):
    with atomic_output(path) as tmp:
        torch.save(state, tmp)


def configure_device(choice):
    # cuBLAS reads this when the first CUDA context is created.
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') not in (':4096:8', ':16:8'):
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)
    torch.set_default_dtype(torch.float32)
    if hasattr(torch.backends, 'fp32_precision'):
        torch.backends.fp32_precision = 'ieee'
        torch.backends.cuda.matmul.fp32_precision = 'ieee'
        torch.backends.cudnn.fp32_precision = 'ieee'
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if choice == 'auto':
        choice = 'cuda' if torch.cuda.is_available() else 'cpu'
    if choice == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA를 사용할 수 없습니다. CUDA용 PyTorch 환경 또는 --device cpu를 선택하세요.')
    return torch.device(choice)


def runtime_info(device):
    return {
        'python': platform.python_version(), 'pytorch': str(torch.__version__),
        'device': str(device), 'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.processor(),
        'torch_cuda': torch.version.cuda, 'dtype': 'float32', 'tf32': False,
        'mixed_precision': False, 'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
    }


def experiment_plan(meta, *, followup=False):
    plan = {
        'protocol_version': 1, 'dataset_fingerprint': meta['fingerprint'], 'vocab_size': meta['vocab_size'],
        'seeds': list(SEEDS), 'models': list(MODELS), 'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
        'context': 128, 'width': 96, 'layers': 4, 'heads': 4, 'ffn_widths': {'A': 384, 'B': 96, 'C': 96},
        'activation': {'A': 'GELU', 'B': 'GELU', 'C': 'sign_run_4_input_groups'},
        'dropout': 0.0, 'init_std': 0.02, 'layer_norm_eps': 1e-5, 'dtype': 'float32',
        'tied_embeddings': True, 'tf32': False, 'mixed_precision': False,
        'optimizer': 'AdamW', 'lr': LR, 'betas': list(BETAS), 'eps': EPS,
        'matrix_weight_decay': DECAY, 'max_grad_norm': MAX_NORM,
        'window_order': 'CPU randperm(seed + epoch), epoch = 1..3', 'selection_epoch': EPOCHS,
    }
    if followup:
        models = (*CONTROLS, *FOLLOWUP_VARIANTS)
        plan.update(
            experiment='sign_run_followup_v1', comparison_split='val', models=list(models),
            ffn_widths={variant: 96 for variant in models},
            activation={
                'B': 'GELU', 'C': 'sign_run_4_input_groups',
                'depth': 'z * (1 - (1-r) * min(1, d/abs(z))); zero at z=0',
                'negative': 'where(z >= 0, z, z*r)',
            },
            r='length of same-sign suffix of four prefix sums / 4',
            d='largest magnitude of a prefix sum opposite in sign to z, or 0',
            scale_gradient='detached; depth slope at zero = 0, negative slope at zero = 1',
        )
    return plan


def bilinear_plan(meta):
    plan = experiment_plan(meta)
    plan.update(
        experiment='bilinear_paired_transfer_v1', comparison_split='val',
        models=list(BILINEAR_VARIANTS),
        ffn_widths={name: BILINEAR_WIDTH for name in BILINEAR_VARIANTS},
        activation={
            'bilinear': 'h = u * v (elementwise)',
            'bilinear_transfer': 'h - send + send[paired_coordinate]',
            'bilinear_shuffled': 'same transfer with L permuted within each token and layer',
        },
        initialization='same full initial state for all three bilinear models per seed',
        projections='u = sum(four input groups of 24); v = Wv x; output = Wo h',
        pairing='adjacent coordinates (0,1), (2,3), ... with simultaneous signed transfers',
        transfer_rate=TRANSFER_RATE, send='transfer_rate * (1 - L/4) * h',
        run_length='sign suffix of the four u prefix sums; undefined final sign uses zero send rate',
        shuffle_rng={
            'train': 'device generator seeded with 1000 * model_seed + epoch (1..3)',
            'val': 'device generator seeded with 1000 * model_seed for each validation pass',
            'granularity': 'independent permutations for each token and layer; fixed batch order on validation',
        },
    )
    return plan


def _bind_run_plan(run_dir, plan, create):
    path = run_dir / 'plan.json'
    if path.exists():
        if read_json(path) != plan:
            raise ValueError('이 실행 폴더는 다른 자료 또는 설정에 연결되어 있습니다. 별도 --run-dir을 사용하세요.')
    elif create:
        save_json(path, plan)
    else:
        raise FileNotFoundError('학습 설정이 없습니다. train을 먼저 실행하세요.')
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()


def bind_plan(run_dir, meta, create, *, followup=False):
    return _bind_run_plan(run_dir, experiment_plan(meta, followup=followup), create)


def make_optimizer(model):
    matrices = [p for p in model.parameters() if p.ndim == 2]
    vectors = [p for p in model.parameters() if p.ndim != 2]
    groups = [{'params': matrices, 'weight_decay': DECAY}, {'params': vectors, 'weight_decay': 0.0}]
    return torch.optim.AdamW(groups, lr=LR, betas=BETAS, eps=EPS)


def loader(dataset, order=None):
    return DataLoader(dataset, batch_size=BATCH_SIZE, sampler=order, drop_last=False,
                      generator=torch.Generator().manual_seed(0))


def epoch_order(size, seed, epoch):
    return torch.randperm(size, generator=torch.Generator().manual_seed(seed + epoch)).tolist()


def run_pass(model, batches, expected_tokens, device, *, optimizer=None, scale_counts=None, shuffle_seed=None):
    training = optimizer is not None
    model.train(training)
    total_nll = torch.zeros((), dtype=torch.float64, device=device)
    tokens = 0
    steps = 0
    forward_options = {}
    if shuffle_seed is not None:
        forward_options['shuffle_generator'] = torch.Generator(device=device).manual_seed(shuffle_seed)
    with torch.set_grad_enabled(training):
        for inputs, targets in batches:
            n = int(targets.ne(PAD).sum())
            inputs, targets = inputs.to(device), targets.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            if scale_counts is not None:
                forward_options.update(scale_counts=scale_counts, valid_mask=targets.ne(PAD))
            logits = model(inputs, **forward_options)
            nll = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=PAD, reduction='sum')
            if training:
                (nll / n).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_NORM, error_if_nonfinite=True)
                optimizer.step()
            total_nll += nll.detach().double()
            tokens += n
            steps += 1
    if not tokens or tokens != expected_tokens:
        raise ValueError(f'유효 정답 수가 계획과 다릅니다. 관측 {tokens}, 기대 {expected_tokens}')
    value = total_nll.item()
    if not math.isfinite(value):
        raise FloatingPointError('유효 정답의 음의 로그확률 합이 유한하지 않습니다.')
    return {'loss': value / tokens, 'nll_sum': value, 'tokens': tokens, 'batches': steps}


def check_models(data_dir, meta, device, *, variants=MODELS):
    train = WindowDataset(data_dir, 'train', metadata=meta)
    if not len(train):
        raise ValueError('사전 검산에 사용할 학습 창이 없습니다.')
    batch = next(iter(loader(train)))
    checks = preflight(meta['vocab_size'], batch, device=device, seed=SEEDS[0], variants=variants)
    return {'runtime': runtime_info(device), 'checks': checks}


def checkpoint_path(run_dir, seed, variant):
    return run_dir / 'checkpoints' / f'{seed}-{variant}.pt'


def initialize_seed(run_dir, meta, plan_id, seed, *, variants=MODELS):
    missing = [v for v in variants if not checkpoint_path(run_dir, seed, v).exists()]
    if missing:
        matched = build_matched_models(meta['vocab_size'], seed, variants=missing)
        for v in missing:
            model = matched[v]
            save_checkpoint(checkpoint_path(run_dir, seed, v), {
                'plan_id': plan_id, 'seed': seed, 'model': v, 'epoch': 0,
                'weights': model.state_dict(), 'history': [], 'optimizer': None,
                'parameters': sum(p.numel() for p in model.parameters()), 'ffn_weights': model.ffn_weight_count(),
            })


def load_checkpoint(run_dir, seed, variant, plan_id, *, final=False):
    state = torch.load(checkpoint_path(run_dir, seed, variant), map_location='cpu', weights_only=True)
    if (state['plan_id'], state['seed'], state['model']) != (plan_id, seed, variant):
        raise ValueError(f'설정과 체크포인트가 일치하지 않습니다 ({seed}-{variant}).')
    epoch = state['epoch']
    if not 0 <= epoch <= EPOCHS or [row['epoch'] for row in state['history']] != list(range(1, epoch + 1)):
        raise ValueError(f'체크포인트의 에포크 기록이 일치하지 않습니다 ({seed}-{variant}).')
    if final and epoch != EPOCHS:
        raise ValueError('최종 시험에는 3에포크를 마친 체크포인트 9개가 필요합니다.')
    return state


def training_record(state):
    return {key: state[key] for key in ('seed', 'model', 'epoch', 'parameters', 'ffn_weights', 'history')}


def train_variant(run_dir, meta, plan_id, train_data, val_data, seed, variant, device, runtime):
    state = load_checkpoint(run_dir, seed, variant, plan_id)
    if state['epoch'] < EPOCHS:
        model = DecoderLM(variant, meta['vocab_size']).to(device)
        model.load_state_dict(state['weights'])
        optimizer = make_optimizer(model)
        if state['epoch']:
            optimizer.load_state_dict(state['optimizer'])
        # Regenerate each pass's stream on resume, independently of the window permutation.
        validation_shuffle_seed = 1000 * seed if variant == 'bilinear_shuffled' else None
        for epoch in range(state['epoch'] + 1, EPOCHS + 1):
            order = epoch_order(len(train_data), seed, epoch)
            train_shuffle_seed = validation_shuffle_seed + epoch if validation_shuffle_seed is not None else None
            train = run_pass(model, loader(train_data, order), meta['splits']['train']['targets'], device,
                             optimizer=optimizer, shuffle_seed=train_shuffle_seed)
            val = run_pass(model, loader(val_data), meta['splits']['val']['targets'], device,
                           shuffle_seed=validation_shuffle_seed)
            state['history'].append({'epoch': epoch, 'train': train, 'val': val, 'runtime': runtime})
            state.update(epoch=epoch, weights=model.state_dict(), optimizer=optimizer.state_dict() if epoch < EPOCHS else None)
            save_checkpoint(checkpoint_path(run_dir, seed, variant), state)
            print(f"seed={seed} {variant} epoch={epoch}/{EPOCHS} train={train['loss']:.6f} val={val['loss']:.6f}", flush=True)
    return training_record(state)


def baseline_controls(baseline_dir, run_dir, meta):
    """Reuse final, matched B/C validation records. Local runs take priority on resume."""
    if not (baseline_dir / 'plan.json').exists():
        if (baseline_dir / 'checkpoints').exists():
            raise ValueError('기준 체크포인트의 plan.json이 없어 데이터와 학습 조건을 확인할 수 없습니다.')
        return {}

    baseline_id = bind_plan(baseline_dir, meta, create=False)
    controls = {}
    for seed in SEEDS:
        for variant in CONTROLS:
            path = checkpoint_path(baseline_dir, seed, variant)
            if not path.exists() or checkpoint_path(run_dir, seed, variant).exists():
                continue
            state = load_checkpoint(baseline_dir, seed, variant, baseline_id)
            if state['epoch'] == EPOCHS:
                record = training_record(state)
                record['source'] = {'kind': 'baseline', 'checkpoint': str(path.resolve()), 'plan_id': baseline_id}
                controls[seed, variant] = record
    return controls


def train_all(data_dir, run_dir, meta, device, *, baseline_dir=None):
    followup = baseline_dir is not None
    controls = baseline_controls(baseline_dir, run_dir, meta) if followup else {}
    train_planned_models(data_dir, run_dir, meta, device, experiment_plan(meta, followup=followup),
                         controls=controls, report_writer=write_followup_report if followup else None)


def train_planned_models(data_dir, run_dir, meta, device, plan, *, controls, report_writer):
    variants = plan['models']
    plan_id = _bind_run_plan(run_dir, plan, create=True)
    for split in ('train', 'val'):
        if meta['splits'][split]['targets'] == 0:
            raise ValueError(f'{split} 분할에 정답 토큰이 없습니다.')
    save_json(run_dir / 'preflight.json', check_models(data_dir, meta, device, variants=variants))
    train_data, val_data = (WindowDataset(data_dir, split, metadata=meta) for split in ('train', 'val'))
    records = []
    runtime = runtime_info(device)
    for seed in SEEDS:
        local = [variant for variant in variants if (seed, variant) not in controls]
        initialize_seed(run_dir, meta, plan_id, seed, variants=local)
        for variant in variants:
            if (seed, variant) in controls:
                records.append(controls[seed, variant])
                print(f'seed={seed} {variant} 기존 3에포크 검증 기록 사용', flush=True)
                continue
            record = train_variant(run_dir, meta, plan_id, train_data, val_data, seed, variant, device, runtime)
            if plan.get('experiment') == 'sign_run_followup_v1':
                record['source'] = {'kind': 'followup', 'plan_id': plan_id}
            records.append(record)
    save_json(run_dir / 'training.json', records)
    if report_writer is not None:
        report_writer(records, run_dir, expected_tokens=meta['splits']['val']['targets'])
        print(f'검증 결과 {run_dir / "validation.md"}', flush=True)


def evaluate_all(data_dir, run_dir, meta, device):
    plan_id = bind_plan(run_dir, meta, create=False)
    completed = []
    for seed in SEEDS:
        for variant in MODELS:
            path = checkpoint_path(run_dir, seed, variant)
            if not path.exists():
                raise FileNotFoundError(f'최종 시험 전에 9개 체크포인트가 필요합니다. 누락 파일 {path.name}')
            load_checkpoint(run_dir, seed, variant, plan_id, final=True)
            completed.append((seed, variant, hashlib.sha256(path.read_bytes()).hexdigest()))

    test_data = WindowDataset(data_dir, 'test', metadata=meta)
    expected = meta['splits']['test']['targets']
    records = []
    for seed, variant, digest in completed:
        path = run_dir / 'test' / f'{seed}-{variant}.json'
        if path.exists():
            record = read_json(path)
            if record['plan_id'] != plan_id or record['checkpoint_sha256'] != digest:
                raise ValueError(f'{path}의 기존 시험 기록과 체크포인트가 일치하지 않습니다.')
        else:
            state = load_checkpoint(run_dir, seed, variant, plan_id, final=True)
            model = DecoderLM(variant, meta['vocab_size']).to(device)
            model.load_state_dict(state['weights'])
            counts = torch.zeros(4, 5, device=device, dtype=torch.int64) if variant == 'C' else None
            stats = run_pass(model, loader(test_data), expected, device, scale_counts=counts)
            record = {
                'seed': seed, 'model': variant, 'plan_id': plan_id, 'checkpoint_sha256': digest,
                'test_loss': stats['loss'], 'test_tokens': stats['tokens'], 'test_nll_sum': stats['nll_sum'],
                'runtime': runtime_info(device), 'parameters': state['parameters'], 'ffn_weights': state['ffn_weights'],
            }
            if counts is not None:
                if not counts.sum(dim=1).eq(expected * 96).all().item():
                    raise RuntimeError('층별 배율 집계의 분모가 유효 정답 수 × 96과 다릅니다.')
                record['scale_counts'] = counts.tolist()
            save_json(path, record)
            print(f"seed={seed} {variant} test={stats['loss']:.6f}", flush=True)
        records.append(record)
    write_report(records, run_dir)
    print(f'보고서 {run_dir / "report.md"}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description='KorQuAD 다음 문자 예측 FFN 부호유지 실험')
    parser.add_argument('stage', choices=['prepare', 'check', 'train', 'evaluate', 'run', 'followup', 'bilinear'])
    parser.add_argument('--data-dir', type=Path, default=Path('data'), help='공통 분할·어휘 저장 폴더')
    parser.add_argument('--run-dir', type=Path, help='결과 폴더 (기본 runs/main, runs/followup 또는 runs/bilinear)')
    parser.add_argument('--baseline-dir', type=Path, help='followup에서 B·C 검증 이력을 읽을 기존 폴더 (기본 runs/main)')
    parser.add_argument('--train-json', type=Path, help='준비 단계에서 사용할 KorQuAD Train 원본')
    parser.add_argument('--dev-json', type=Path, help='준비 단계에서 사용할 KorQuAD Dev 원본')
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    args = parser.parse_args(argv)
    is_followup = args.stage == 'followup'
    if args.run_dir is None:
        args.run_dir = Path('runs') / (args.stage if args.stage in ('followup', 'bilinear') else 'main')
    if is_followup:
        args.baseline_dir = args.baseline_dir or Path('runs/main')
        if args.run_dir.resolve() == args.baseline_dir.resolve():
            raise ValueError('후속 결과 폴더와 기존 B·C 기준 폴더에는 서로 다른 경로를 지정하세요.')
    elif args.baseline_dir is not None:
        parser.error('--baseline-dir은 followup에서 사용하세요.')
    prepares_data = args.stage in ('prepare', 'run', 'followup', 'bilinear')
    if not prepares_data and (args.train_json or args.dev_json):
        parser.error('--train-json 및 --dev-json은 prepare, run, followup 또는 bilinear에 사용하세요.')
    needs_preparation = args.train_json or args.dev_json or not (args.data_dir / 'metadata.json').exists()
    if args.stage == 'prepare' or (prepares_data and needs_preparation):
        meta = prepare_data(args.data_dir, train_path=args.train_json, dev_path=args.dev_json)
    else:
        meta = load_metadata(args.data_dir)
    if args.stage == 'prepare':
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return
    device = configure_device(args.device)
    if args.stage == 'check':
        print(json.dumps(check_models(args.data_dir, meta, device), indent=2, ensure_ascii=False))
        return
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(args.run_dir / '.run.lock', timeout=0):
        if args.stage == 'bilinear':
            train_planned_models(args.data_dir, args.run_dir, meta, device, bilinear_plan(meta),
                                 controls={}, report_writer=write_bilinear_report)
            return
        if args.stage in ('train', 'run', 'followup'):
            train_all(args.data_dir, args.run_dir, meta, device, baseline_dir=args.baseline_dir)
        if args.stage in ('evaluate', 'run'):
            evaluate_all(args.data_dir, args.run_dir, meta, device)


if __name__ == '__main__':
    main()
