"""Checkpointed matched training with a train-only EMA queue and no test loader."""
from __future__ import annotations

import argparse
import copy
import importlib.metadata
import math
import random
import sys
import time

import numpy as np
import torch
from transformers import get_linear_schedule_with_warmup

from .boundary_contrast import MASTER, ARMS, BoundaryEncoder, TrainQueue, effective_config, ema_update, load_data
from .model import joint_loss
from .train import autocast, evaluate
from .train_full import atomic_save, capture_rng, restore_rng, epoch_batches, export_dev_predictions
from .train_linear_span import model_fingerprint
from tools.audit_common import ROOT, read_json, sha256, write_json

CODE_FILES = ('src/boundary_contrast.py', 'src/train_boundary_contrast.py', 'src/native_baselines.py',
              'src/vicorpreviews_data.py', 'src/train.py', 'src/model.py', 'src/alignment.py',
              'src/train_full.py', 'src/train_linear_span.py', 'src/linear_span.py',
              'tools/audit_common.py', 'tools/prepare_vicorpreviews_v1.py')
PACKAGES = ('torch', 'transformers', 'tokenizers', 'pyvi', 'scikit-learn', 'numpy')


def code_hashes():
    return {p: sha256(ROOT / p) for p in CODE_FILES}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--recovery', action='store_true')
    parser.add_argument('--stop-update', type=int, default=0)
    args = parser.parse_args()
    master = read_json(MASTER)
    if args.seed not in master['seeds'] or ((args.recovery or args.stop_update) and not args.smoke):
        raise ValueError('Undeclared run or recovery flags outside smoke')
    config = effective_config(master, args.smoke)
    out = ROOT / master['output_dir']
    lock = read_json(out / 'suite_lock.json')
    if lock['master'] != master or lock['code_sha256'] != code_hashes():
        raise ValueError('Preflight lock differs')
    for path, expected in lock['input_sha256'].items():
        if sha256(__import__('pathlib').Path(path)) != expected:
            raise ValueError(f'Frozen input differs: {path}')
    directory = ROOT / master['smoke_output_dir' if args.smoke else 'output_dir'] / args.arm / f'seed{args.seed}'
    if args.recovery:
        directory = directory.with_name(directory.name + '_recovery')
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'result.json').exists():
        raise ValueError('Completed run must be validated and skipped by supervisor')
    identity = {'lock_sha256': sha256(out / 'suite_lock.json'), 'code_sha256': code_hashes(),
                'arm': args.arm, 'seed': args.seed, 'smoke_only': args.smoke, 'recovery': args.recovery}
    views, fingerprints, datasets, audit, groups, reliable = load_data(master, args.smoke)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for declared smoke/full runs')
    device = torch.device('cuda')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)
    model = BoundaryEncoder(config).to(device)
    teacher = copy.deepcopy(model).requires_grad_(False).eval()
    teacher.encoder.gradient_checkpointing_disable()
    initial = model_fingerprint(model)
    queue = TrainQueue(master['queue_size'], model.encoder.config.hidden_size,
                       datasets['train'].values['main_labels'], groups, reliable).to(device)
    sampling_rng = torch.Generator().manual_seed(args.seed + 241024)
    encoder = list(model.encoder.parameters())
    encoder_ids = {id(p) for p in encoder}
    heads = [p for p in model.parameters() if id(p) not in encoder_ids]
    optimizer = torch.optim.AdamW([{'params': encoder, 'lr': config['encoder_lr']},
                                  {'params': heads, 'lr': config['head_lr']}], weight_decay=config['weight_decay'])
    batches = math.ceil(len(datasets['train']) / config['batch_size'])
    updates_per_epoch = math.ceil(batches / config['grad_accum'])
    total_updates = updates_per_epoch * config['epochs']
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_updates * config['warmup_ratio']), total_updates)
    scaler = torch.amp.GradScaler('cuda', enabled=config['mixed_precision'] == 'fp16')
    counts = torch.bincount(datasets['train'].values['main_labels'], minlength=3).float()
    metadata = {**identity, 'config': config, 'subset_fingerprints': fingerprints, 'alignment': audit,
                'initial_model_state_sha256': initial, 'initial_teacher_state_sha256': model_fingerprint(teacher),
                'parameters': sum(p.numel() for p in model.parameters()), 'class_counts_train_only': counts.tolist(),
                'environment': {p: importlib.metadata.version(p) for p in PACKAGES},
                'updates_per_epoch': updates_per_epoch, 'test_loaded': False,
                'annotation_policy': 'Unmodified native labels; semantic human review remains pending'}
    if metadata['environment'] != lock['environment']:
        raise ValueError('Runtime packages differ from preflight')
    path = directory / 'metadata.json'
    if path.exists() and read_json(path) != __import__('json').loads(__import__('json').dumps(metadata)):
        raise ValueError('Resume metadata mismatch')
    write_json(path, metadata)
    first_epoch, start_batch, update, best, best_epoch = 1, 0, 0, -1., None
    history, losses, previous_elapsed, resume_count = [], [], 0., 0
    diagnostics = {'contrastive_anchor_observations': 0, 'negative_observations': 0, 'enqueued_train_observations': 0}
    checkpoint = directory / 'last_checkpoint.pt'
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if state['identity'] != identity:
            raise ValueError('Checkpoint identity mismatch')
        model.load_state_dict(state['model'])
        teacher.load_state_dict(state['teacher'])
        queue.load_state_dict(state['queue'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        sampling_rng.set_state(state['sampling_rng'])
        first_epoch, start_batch, update = state['epoch'], state['next_batch'], state['update']
        best, best_epoch, history, losses = state['best'], state['best_epoch'], state['history'], state['losses']
        diagnostics, previous_elapsed = state['diagnostics'], state['elapsed_seconds']
        resume_count = state['resume_count'] + 1
        restore_rng(state['rng'])
        del state
        write_json(directory / 'history.json', history)
    started = time.monotonic()
    elapsed = lambda: previous_elapsed + time.monotonic() - started
    torch.cuda.reset_peak_memory_stats()

    def verify_inputs():
        if sha256(out / 'suite_lock.json') != identity['lock_sha256'] or code_hashes() != identity['code_sha256']:
            raise ValueError('Code/lock changed during run')
        if any(p.requires_grad or p.grad is not None for p in teacher.parameters()):
            raise ValueError('EMA teacher received a gradient')

    def save_checkpoint(epoch, next_batch):
        verify_inputs()
        atomic_save({'identity': identity, 'model': model.state_dict(), 'teacher': teacher.state_dict(),
                     'queue': queue.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                     'scaler': scaler.state_dict(), 'rng': capture_rng(), 'sampling_rng': sampling_rng.get_state(),
                     'epoch': epoch, 'next_batch': next_batch, 'update': update, 'best': best, 'best_epoch': best_epoch,
                     'history': history, 'losses': losses, 'diagnostics': diagnostics,
                     'elapsed_seconds': elapsed(), 'resume_count': resume_count}, checkpoint)

    for epoch in range(first_epoch, config['epochs'] + 1):
        model.train()
        teacher.eval()
        optimizer.zero_grad(set_to_none=True)
        weights = None
        if epoch >= config['drw_start_epoch']:
            beta = config['cb_beta']
            weights = (1 - beta) / (1 - beta ** counts.clamp_min(1))
            weights = (weights / weights.mean()).to(device)
        for index, cpu in enumerate(epoch_batches(datasets['train'], args.seed, epoch, config['batch_size'], start_batch), start=start_batch):
            batch = {k: v.to(device) for k, v in cpu.items()}
            accumulation = min(config['grad_accum'], batches - index // config['grad_accum'] * config['grad_accum'])
            with autocast(config, device):
                first = model(batch['input_ids'], batch['attention_mask'])
                second = model(batch['input_ids'], batch['attention_mask'])
                main_loss = joint_loss({'main': first['main']}, {'main': second['main']}, batch, config, weights)
                with torch.no_grad():
                    positive = teacher(batch['input_ids'], batch['attention_mask'])['pooled']
            # FP32 contrastive math avoids BF16 underflow in small-temperature softmax.
            contrast, stats = queue.loss(first['pooled'], second['pooled'], positive,
                                         batch['main_labels'], batch['train_index'], teacher.classifier,
                                         master, args.arm, sampling_rng)
            coefficient = 0. if args.arm == 'r0' else master['contrastive_weight']
            loss = main_loss.float() + coefficient * contrast
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite objective')
            scaler.scale(loss / accumulation).backward()
            queue.enqueue(positive, batch['train_index'], batch['main_labels'])
            diagnostics['contrastive_anchor_observations'] += stats['anchors']
            diagnostics['negative_observations'] += stats['negatives']
            diagnostics['enqueued_train_observations'] += len(batch['train_index'])
            losses.append([float(main_loss.detach()), float(contrast.detach()), float(loss.detach())])
            if (index + 1) % config['grad_accum'] == 0 or index + 1 == batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                ema_update(model, teacher, master['momentum'])
                update += 1
                if update % config['progress_every_updates'] == 0 or index + 1 == batches:
                    progress = {'phase': 'training', 'epoch': epoch, 'batch': index + 1, 'batches_per_epoch': batches,
                                'update': update, 'total_updates': total_updates, 'elapsed_seconds': elapsed(),
                                'recent_losses_main_contrast_total': np.mean(losses[-100:], axis=0).tolist(),
                                'queue_filled': int(queue.filled), 'diagnostics': diagnostics, 'test_loaded': False}
                    write_json(directory / 'progress.json', progress)
                    print(progress, flush=True)
                stopping = (out / 'STOP_REQUESTED').exists() or (args.stop_update and update == args.stop_update)
                if stopping or update % config['checkpoint_every_updates'] == 0 or index + 1 == batches:
                    save_checkpoint(epoch, index + 1)
                if stopping:
                    write_json(directory / 'progress.json', {'phase': 'paused', 'epoch': epoch, 'update': update,
                                                              'next_batch': index + 1, 'test_loaded': False})
                    return 75
        score = evaluate(model, datasets['dev'], config, device)
        history.append({'epoch': epoch, 'primary_dev': score, 'mean_losses_main_contrast_total': np.mean(losses, axis=0).tolist(),
                        'elapsed_seconds': elapsed(), 'drw_active': weights is not None})
        if score['macro_f1'] > best:
            best, best_epoch = score['macro_f1'], epoch
            # Epoch-specific files prevent an interrupted later save poisoning resume selection.
            atomic_save(model.state_dict(), directory / f'model_epoch{epoch}.pt')
        start_batch, losses = 0, []
        write_json(directory / 'history.json', history)
        save_checkpoint(epoch + 1, 0)
        print({'phase': 'epoch_complete', 'epoch': epoch, 'dev_macro_f1': score['macro_f1']}, flush=True)
    selected = directory / f'model_epoch{best_epoch}.pt'
    model.load_state_dict(torch.load(selected, map_location='cpu', weights_only=True))
    prediction = directory / 'dev_predictions.jsonl'
    export_dev_predictions(model, datasets['dev'], views['dev'], config, device, prediction)
    score = evaluate(model, datasets['dev'], config, device)
    verify_inputs()
    result = {**identity, 'primary_dev': score, 'best_epoch': best_epoch, 'selected_model_file': selected.name,
              'selected_model_sha256': sha256(selected), 'dev_predictions_sha256': sha256(prediction),
              'updates_completed': update, 'elapsed_seconds': elapsed(), 'resume_count': resume_count,
              'peak_cuda_allocated_gib': torch.cuda.max_memory_allocated() / 1024**3,
              'diagnostics': diagnostics, 'test_loaded': False,
              'interpretation': 'Native-label LAHN-style controlled adaptation; not exact upstream reproduction'}
    write_json(directory / 'result.json', result)
    write_json(directory / 'progress.json', {'phase': 'complete', 'test_loaded': False})
    return 0


if __name__ == '__main__':
    sys.exit(main())
