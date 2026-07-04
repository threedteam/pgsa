import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pgsa_code.models.pgsa_model import PGSAModel
from pgsa_code.dataset import ElectronicNoseDataset


class Config:
    DATA_DIR = "./data/proc_data/sample"
    SPLITS_PATH = "./data/datasets/splits.json"
    EMBEDDINGS_PATH = "./data/semantic_embeddings/gpt2/composite_prototype_embeddings.npz"
    RESULTS_DIR = "./results"
    CHECKPOINT_DIR = "./checkpoints"

    INPUT_DIM = 22
    NUM_CLASSES = 2
    NUM_RUNS = 10

    HIDDEN_DIM = 256
    NUM_HEADS = 4
    PATCH_LENGTH = 32
    STRIDE = 8
    KERNEL_SIZE = 3
    NUM_PATCH_CONV_BLOCKS = 2
    PATCH_CONV_DROPOUT = 0.1
    WAVELET_NAME = 'db4'
    WAVELET_LEVEL = 3
    DROPOUT = 0.1

    LLM_TYPE = 'gpt2'
    LLM_PATH = None
    FREEZE_LLM = True
    MAX_PROMPT_LENGTH = 1024

    LAMBDA_SEM = 0.05
    LAMBDA_CONS = 0.05

    EPOCHS = 100
    BATCH_SIZE = 32
    LR = 1e-4
    WEIGHT_DECAY = 1e-5
    GRAD_CLIP = 1.0

    POS_WEIGHT = 1.0
    NEG_WEIGHT = 3.0

    PATIENCE = 10
    WARMUP_EPOCHS = 5

    SEED = 2026
    USE_AMP = True
    NUM_WORKERS = 0


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate_fn(batch):
    X_list, clinical_list, y_list = [], [], []
    for item in batch:
        if isinstance(item[0], tuple):
            X, clinical = item[0]
            clinical_list.append(clinical)
        else:
            X = item[0]
            clinical_list.append({})
        X_list.append(X)
        y_list.append(item[1])
    X_batch = torch.stack(X_list)
    y_batch = torch.stack(y_list)
    return X_batch, clinical_list, y_batch


def compute_metrics(preds, targets, probs=None):
    acc = accuracy_score(targets, preds)
    pre = precision_score(targets, preds, zero_division=0)
    sens = recall_score(targets, preds, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(targets, preds, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = f1_score(targets, preds, zero_division=0)
    auc = 0.0
    if probs is not None:
        try:
            auc = roc_auc_score(targets, probs)
        except ValueError:
            pass
    return {
        'Sens': round(sens * 100, 2), 'Spec': round(spec * 100, 2),
        'Acc': round(acc * 100, 2), 'Pre': round(pre * 100, 2),
        'F1': round(f1 * 100, 2), 'AUC': round(auc * 100, 2),
        'TP': int(tp), 'TN': int(tn), 'FP': int(fp), 'FN': int(fn),
    }


def train_one_run(dataset, train_idx, val_idx, test_idx, config, run_id, device):
    set_seed(config.SEED + run_id)

    train_ds = Subset(dataset, train_idx)
    val_ds = Subset(dataset, val_idx)
    test_ds = Subset(dataset, test_idx)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True,
                              num_workers=config.NUM_WORKERS, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False,
                            num_workers=config.NUM_WORKERS, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE, shuffle=False,
                             num_workers=config.NUM_WORKERS, collate_fn=collate_fn)

    model = PGSAModel(
        input_dim=config.INPUT_DIM, hidden_dim=config.HIDDEN_DIM,
        num_classes=config.NUM_CLASSES, num_heads=config.NUM_HEADS,
        patch_length=config.PATCH_LENGTH, stride=config.STRIDE,
        kernel_size=config.KERNEL_SIZE,
        num_patch_conv_blocks=config.NUM_PATCH_CONV_BLOCKS,
        patch_conv_dropout=config.PATCH_CONV_DROPOUT,
        wavelet_name=config.WAVELET_NAME, wavelet_level=config.WAVELET_LEVEL,
        dropout=config.DROPOUT, prototype_embeddings_path=config.EMBEDDINGS_PATH,
        llm_type=config.LLM_TYPE, freeze_llm=config.FREEZE_LLM,
        max_prompt_length=config.MAX_PROMPT_LENGTH,
        lambda_sem=config.LAMBDA_SEM, lambda_cons=config.LAMBDA_CONS,
    ).to(device)

    class_weights = torch.tensor([config.NEG_WEIGHT, config.POS_WEIGHT]).to(device)
    model.class_weight = nn.Parameter(class_weights, requires_grad=False)

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.LR, weight_decay=config.WEIGHT_DECAY,
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.EPOCHS - config.WARMUP_EPOCHS, eta_min=config.LR * 0.01,
    )

    scaler = torch.amp.GradScaler('cuda') if config.USE_AMP and device.type == 'cuda' else None

    best_val_f1 = 0.0
    patience_counter = 0
    best_model_state = None

    for epoch in range(config.EPOCHS):
        model.train()
        train_loss = 0.0
        train_preds, train_targets = [], []

        for batch in train_loader:
            X, clinicals, y = batch
            if X.size(0) == 0:
                continue
            X = X.to(device)
            if y.dim() > 1:
                y = y.squeeze()
            if y.dim() == 0:
                y = y.unsqueeze(0)
            y = y.long().to(device)

            optimizer.zero_grad()

            if scaler is not None:
                with torch.amp.autocast('cuda'):
                    outputs = model(X, clinical_data=clinicals)
                    loss, _ = model.compute_loss(outputs, y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(X, clinical_data=clinicals)
                loss, _ = model.compute_loss(outputs, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
                optimizer.step()

            train_loss += loss.item()
            train_preds.extend(torch.argmax(outputs["logits"], dim=1).cpu().numpy())
            train_targets.extend(y.cpu().numpy())

        if scheduler is not None and epoch >= config.WARMUP_EPOCHS:
            scheduler.step()

        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for batch in val_loader:
                X, clinicals, y = batch
                if X.size(0) == 0:
                    continue
                X = X.to(device)
                if y.dim() > 1:
                    y = y.squeeze()
                if y.dim() == 0:
                    y = y.unsqueeze(0)
                y = y.long().to(device)
                logits = model(X, clinical_data=clinicals)["logits"]
                val_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
                val_targets.extend(y.cpu().numpy())

        val_metrics = compute_metrics(np.array(val_preds), np.array(val_targets))

        if (epoch + 1) % 10 == 0 or epoch == 0:
            train_metrics = compute_metrics(np.array(train_preds), np.array(train_targets))
            print(f'  Run {run_id+1} Epoch {epoch+1}/{config.EPOCHS}: '
                  f'train_loss={train_loss/len(train_loader):.4f} '
                  f'train_Acc={train_metrics["Acc"]:.1f}% '
                  f'val_Acc={val_metrics["Acc"]:.1f}% '
                  f'val_Sens={val_metrics["Sens"]:.1f}% '
                  f'val_Spec={val_metrics["Spec"]:.1f}%')

        if val_metrics['F1'] > best_val_f1:
            best_val_f1 = val_metrics['F1']
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.PATIENCE:
                print(f'  Run {run_id+1} early stopping at epoch {epoch+1} (best F1={best_val_f1:.2f}%)')
                break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    model.to(device)
    model.eval()

    test_preds, test_targets, test_probs = [], [], []
    with torch.no_grad():
        for batch in test_loader:
            X, clinicals, y = batch
            if X.size(0) == 0:
                continue
            X = X.to(device)
            if y.dim() > 1:
                y = y.squeeze()
            if y.dim() == 0:
                y = y.unsqueeze(0)
            y_np = y.cpu().numpy()
            logits = model(X, clinical_data=clinicals)["logits"]
            probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            test_preds.extend(preds)
            test_targets.extend(y_np)
            test_probs.extend(probs)

    test_metrics = compute_metrics(np.array(test_preds), np.array(test_targets), probs=np.array(test_probs))

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    ckpt_path = os.path.join(config.CHECKPOINT_DIR, f'pgsa_{config.LLM_TYPE}_run{run_id+1}.pth')
    torch.save({'model_state_dict': best_model_state, 'test_metrics': test_metrics, 'run_id': run_id}, ckpt_path)

    return test_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--llm_type', type=str, default='gpt2')
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--lambda_sem', type=float, default=0.8)
    parser.add_argument('--lambda_cons', type=float, default=1.0)
    parser.add_argument('--wavelet_name', type=str, default='db4')
    parser.add_argument('--patch_length', type=int, default=128)
    parser.add_argument('--stride', type=int, default=32)
    parser.add_argument('--num_heads', type=int, default=8)
    parser.add_argument('--embeddings_path', type=str, default=None)
    args = parser.parse_args()

    config = Config()
    config.LLM_TYPE = args.llm_type
    config.NUM_RUNS = args.runs
    config.BATCH_SIZE = args.batch
    config.LR = args.lr
    config.LAMBDA_SEM = args.lambda_sem
    config.LAMBDA_CONS = args.lambda_cons
    config.WAVELET_NAME = args.wavelet_name
    config.PATCH_LENGTH = args.patch_length
    config.STRIDE = args.stride
    config.NUM_HEADS = args.num_heads
    if args.embeddings_path is not None:
        config.EMBEDDINGS_PATH = args.embeddings_path

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    dataset = ElectronicNoseDataset(config.DATA_DIR, include_clinical=True)
    print(f'Dataset: {len(dataset)} samples, distribution: {dataset.get_label_distribution()}')

    with open(config.SPLITS_PATH, 'r') as f:
        splits = json.load(f)

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    all_results = []
    for run_id in range(config.NUM_RUNS):
        split = splits[f'run_{run_id}']
        train_idx = split['train_indices']
        val_idx = split['val_indices']
        test_idx = split['test_indices']

        print(f'\n{"="*60}')
        print(f'Run {run_id+1}/{config.NUM_RUNS} (seed={split["seed"]})')
        print(f'  Train: {len(train_idx)} (pos={split["train_pos"]}, neg={split["train_neg"]})')
        print(f'  Val: {len(val_idx)} (pos={split["val_pos"]}, neg={split["val_neg"]})')
        print(f'  Test: {len(test_idx)} (pos={split["test_pos"]}, neg={split["test_neg"]})')
        print(f'{"="*60}')

        metrics = train_one_run(dataset, train_idx, val_idx, test_idx, config, run_id, device)
        all_results.append(metrics)
        print(f'  Result: Sens={metrics["Sens"]:.2f}%, Spec={metrics["Spec"]:.2f}%, '
              f'Acc={metrics["Acc"]:.2f}%, Pre={metrics["Pre"]:.2f}%, F1={metrics["F1"]:.2f}%')

        if device.type == 'cuda':
            torch.cuda.empty_cache()

    avg_results = {}
    for key in ['Sens', 'Spec', 'Acc', 'Pre', 'F1', 'AUC']:
        values = [r[key] for r in all_results]
        avg_results[f'avg_{key}'] = round(np.mean(values), 2)
        avg_results[f'std_{key}'] = round(np.std(values), 2)

    print(f'\n{"="*60}')
    print(f'PGSA Results ({config.NUM_RUNS} runs average)')
    print(f'{"="*60}')
    print(f'  Sensitivity:  {avg_results["avg_Sens"]:.2f} +- {avg_results["std_Sens"]:.2f}%')
    print(f'  Specificity:  {avg_results["avg_Spec"]:.2f} +- {avg_results["std_Spec"]:.2f}%')
    print(f'  Accuracy:     {avg_results["avg_Acc"]:.2f} +- {avg_results["std_Acc"]:.2f}%')
    print(f'  Precision:    {avg_results["avg_Pre"]:.2f} +- {avg_results["std_Pre"]:.2f}%')
    print(f'  F1-Score:     {avg_results["avg_F1"]:.2f} +- {avg_results["std_F1"]:.2f}%')
    print(f'  AUC:          {avg_results["avg_AUC"]:.2f} +- {avg_results["std_AUC"]:.2f}%')

    results_data = {
        'model': 'PGSA',
        'config': {
            'llm_type': config.LLM_TYPE, 'hidden_dim': config.HIDDEN_DIM,
            'num_heads': config.NUM_HEADS, 'patch_length': config.PATCH_LENGTH,
            'stride': config.STRIDE, 'wavelet_name': config.WAVELET_NAME,
            'wavelet_level': config.WAVELET_LEVEL, 'epochs': config.EPOCHS,
            'batch_size': config.BATCH_SIZE, 'lr': config.LR,
            'lambda_sem': config.LAMBDA_SEM, 'lambda_cons': config.LAMBDA_CONS,
            'num_runs': config.NUM_RUNS,
        },
        'per_run_results': all_results,
        'average_results': avg_results,
    }
    import datetime
    timestamp = datetime.datetime.now().strftime('%m%d_%H%M')
    result_path = os.path.join(config.RESULTS_DIR, f'pgsa_{config.LLM_TYPE}_{timestamp}.json')
    with open(result_path, 'w') as f:
        json.dump(results_data, f, indent=2, ensure_ascii=False)
    print(f'\nResults saved to: {result_path}')


if __name__ == '__main__':
    main()
