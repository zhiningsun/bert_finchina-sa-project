# binary_train.py
import torch
import pandas as pd
import random
import numpy as np
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, f1_score
from tqdm import tqdm
import time
from torch.optim import AdamW
from config import Config
from dataset_util import MultiTaskDataset, save_encoders
from model import BertMultiTaskClassifier
from transformers import BertTokenizer, DataCollatorWithPadding
from data_utils import merge_to_binary

# 加载配置
conf = Config()


def set_seed(seed: int):
    """固定随机种子，确保实验可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_one_epoch(model, dataloader, optimizer, scheduler, device, epoch, scaler=None, log_interval=50):
    """训练一个 epoch，支持混合精度（AMP）"""
    model.train()
    total_loss = 0
    start_time = time.time()
    use_amp = scaler is not None and device.type == 'cuda'

    progress_bar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Epoch {epoch + 1}")
    for step, batch in progress_bar:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        sent_labels = batch['sentiment_label'].to(device)
        warn_labels = batch['warning_label'].to(device)

        optimizer.zero_grad()
        if use_amp:
            with torch.cuda.amp.autocast():
                outputs = model(input_ids, attention_mask, sentiment_labels=sent_labels, warning_labels=warn_labels)
                loss = outputs['loss']
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), conf.MAX_GRAD_NORM)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(input_ids, attention_mask, sentiment_labels=sent_labels, warning_labels=warn_labels)
            loss = outputs['loss']
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), conf.MAX_GRAD_NORM)
            optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        current_loss = total_loss / (step + 1)

        progress_bar.set_postfix({
            'loss': f"{current_loss:.4f}",
            'lr': f"{scheduler.get_last_lr()[0]:.2e}"
        })

        if (step + 1) % log_interval == 0:
            elapsed = time.time() - start_time
            print(f"\n[Epoch {epoch + 1}, Step {step + 1}/{len(dataloader)}] "
                  f"Avg Loss: {current_loss:.4f} | "
                  f"LR: {scheduler.get_last_lr()[0]:.2e} | "
                  f"Time: {elapsed:.1f}s")

    avg_loss = total_loss / len(dataloader)
    return avg_loss


def evaluate(model, dataloader, device, le_sent, le_warn, dataset_name="Validation"):
    """评估模型，返回加权F1和宏平均F1（用于早停）"""
    model.eval()
    all_sent_preds, all_sent_trues = [], []
    all_warn_preds, all_warn_trues = [], []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Evaluating {dataset_name}"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            outputs = model(input_ids, attention_mask)
            sent_preds = torch.argmax(outputs['sent_logits'], dim=1)
            warn_preds = torch.argmax(outputs['warn_logits'], dim=1)
            all_sent_preds.extend(sent_preds.cpu().numpy())
            all_sent_trues.extend(batch['sentiment_label'].cpu().numpy())
            all_warn_preds.extend(warn_preds.cpu().numpy())
            all_warn_trues.extend(batch['warning_label'].cpu().numpy())

    print(f"\n{'=' * 60}")
    print(f"{dataset_name} - Sentiment Classification")
    print(classification_report(all_sent_trues, all_sent_preds, target_names=le_sent.classes_, digits=4))

    # 计算情感分类的加权F1和宏平均F1
    weighted_f1_sent = f1_score(all_sent_trues, all_sent_preds, average='weighted')
    macro_f1_sent = f1_score(all_sent_trues, all_sent_preds, average='macro')

    # 预警类型：只显示总体指标（类别太多）
    macro_f1_warn = f1_score(all_warn_trues, all_warn_preds, average='macro')
    weighted_f1_warn = f1_score(all_warn_trues, all_warn_preds, average='weighted')
    print(f"{dataset_name} - Warning Type: Macro F1={macro_f1_warn:.4f}, Weighted F1={weighted_f1_warn:.4f}")
    print('=' * 60)

    # 返回情感分类的两个F1指标（用于早停决策）
    return weighted_f1_sent, macro_f1_sent


def train_main():
    # ========== 固定随机种子 ==========
    set_seed(conf.RANDOM_SEED)

    print("Loading data...")
    df_train = pd.read_parquet(conf.TRAIN_EXPLODED)
    df_val = pd.read_parquet(conf.VAL_EXPLODED)
    print(f"Train samples: {len(df_train)}, Val samples: {len(df_val)}")

    # ======== 合并标签为二分类 ========
    df_train['sentiment_level'] = df_train['sentiment_level'].apply(merge_to_binary)
    df_val['sentiment_level'] = df_val['sentiment_level'].apply(merge_to_binary)
    # 过滤掉可能出现的 'unknown'
    df_train = df_train[df_train['sentiment_level'] != 'unknown']
    df_val = df_val[df_val['sentiment_level'] != 'unknown']
    print("Labels merged into binary: negative / non_negative")
    # =======================================

    # 编码标签（使用训练+验证并集，防止验证集出现未见标签）
    all_sent_labels = pd.concat([df_train['sentiment_level'], df_val['sentiment_level']]).astype(str)
    all_warn_labels = pd.concat([df_train['label_type'], df_val['label_type']]).fillna('unknown').astype(str)

    le_sent = LabelEncoder()
    le_warn = LabelEncoder()
    le_sent.fit(all_sent_labels)
    le_warn.fit(all_warn_labels)

    df_train['sentiment_encoded'] = le_sent.transform(df_train['sentiment_level'].astype(str))
    df_val['sentiment_encoded'] = le_sent.transform(df_val['sentiment_level'].astype(str))
    df_train['warning_encoded'] = le_warn.transform(df_train['label_type'].fillna('unknown').astype(str))
    df_val['warning_encoded'] = le_warn.transform(df_val['label_type'].fillna('unknown').astype(str))

    save_encoders(le_sent, le_warn)
    print(f"Sentiment classes: {len(le_sent.classes_)}, Warning classes: {len(le_warn.classes_)}")

    # 初始化分词器
    tokenizer = BertTokenizer.from_pretrained(conf.MODEL_NAME)
    print("Tokenizer loaded.")

    # 构建 Dataset（不做 padding，交给 DataCollatorWithPadding 动态处理）
    train_dataset = MultiTaskDataset(
        df_train['processed_text'].tolist(),
        df_train['sentiment_encoded'].tolist(),
        df_train['warning_encoded'].tolist(),
        tokenizer, conf.MAX_LENGTH
    )
    val_dataset = MultiTaskDataset(
        df_val['processed_text'].tolist(),
        df_val['sentiment_encoded'].tolist(),
        df_val['warning_encoded'].tolist(),
        tokenizer, conf.MAX_LENGTH
    )

    # 使用动态 padding collator（每个 batch 按该 batch 最长样本填充，减少计算浪费）
    collator = DataCollatorWithPadding(tokenizer=tokenizer, padding=True)
    train_loader = DataLoader(train_dataset, batch_size=conf.BATCH_SIZE, shuffle=True,
                              collate_fn=collator, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=conf.BATCH_SIZE, shuffle=False,
                            collate_fn=collator, num_workers=4, pin_memory=True)
    print(f"Train loader: {len(train_loader)} batches, Val loader: {len(val_loader)} batches")

    # 模型
    model = BertMultiTaskClassifier(
        conf.MODEL_NAME,
        num_sentiment_classes=len(le_sent.classes_),
        num_warning_classes=len(le_warn.classes_),
        sentiment_weight=None,
        warning_weight=None,
        focal_gamma=conf.FOCAL_GAMMA
    ).to(conf.DEVICE)

    # 启用梯度检查点以降低显存占用
    if hasattr(model.bert, 'gradient_checkpointing_enable'):
        model.bert.gradient_checkpointing_enable()
        print("Gradient checkpointing enabled.")

    print("Model initialized.")

    # 优化器与调度器
    optimizer = AdamW(model.parameters(), lr=conf.LEARNING_RATE, weight_decay=conf.WEIGHT_DECAY)
    total_steps = len(train_loader) * conf.EPOCHS
    warmup_steps = int(conf.WARMUP_RATIO * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps,
                                                num_training_steps=total_steps)
    print(f"Total steps: {total_steps}, Warmup steps: {warmup_steps}")

    # 混合精度 scaler（仅在 CUDA 可用时启用）
    scaler = torch.cuda.amp.GradScaler(enabled=conf.DEVICE.type == 'cuda')

    # ========== 双指标早停追踪 ==========
    best_weighted_f1 = 0.0
    best_macro_f1 = 0.0
    best_epoch = 0
    patience_counter = 0
    PATIENCE = 2  # 连续2轮无提升则早停
    TOLERANCE = 0.01  # 宏平均F1允许的下降幅度
    best_model_path = 'bert_binary_best_model.pt'

    print("\n" + "=" * 60)
    print("Starting training with dual-metric early stopping...")
    print(f"Early stopping patience: {PATIENCE}, Macro F1 tolerance: {TOLERANCE}")
    print("=" * 60)

    for epoch in range(conf.EPOCHS):
        # 训练一个epoch
        avg_loss = train_one_epoch(model, train_loader, optimizer, scheduler, conf.DEVICE, epoch, scaler=scaler, log_interval=50)
        print(f"\nEpoch {epoch + 1} finished, Avg Training Loss: {avg_loss:.4f}")

        # 验证集评估（获取加权F1和宏平均F1）
        weighted_f1, macro_f1 = evaluate(model, val_loader, conf.DEVICE, le_sent, le_warn, dataset_name="Validation")

        # ===== 双指标早停判断 =====
        # 条件：加权F1提升 且 宏平均F1不低于历史最佳减去容忍度
        if weighted_f1 > best_weighted_f1 and macro_f1 >= best_macro_f1 - TOLERANCE:
            best_weighted_f1 = weighted_f1
            best_macro_f1 = macro_f1
            best_epoch = epoch + 1
            patience_counter = 0
            # 保存当前最优模型
            torch.save(model.state_dict(), best_model_path)
            print(f"New best model saved at Epoch {best_epoch} with Weighted F1: {best_weighted_f1:.4f}, Macro F1: {best_macro_f1:.4f}")
        else:
            patience_counter += 1
            print(f"No significant improvement for {patience_counter} epoch(s).")
            print(f"   Current: Weighted={weighted_f1:.4f}, Macro={macro_f1:.4f}")
            print(f"   Best: Weighted={best_weighted_f1:.4f}, Macro={best_macro_f1:.4f} (Epoch {best_epoch})")

        # ===== 早停触发 =====
        if patience_counter >= PATIENCE:
            print(f"Early stopping triggered at Epoch {epoch + 1}. Best was Epoch {best_epoch}.")
            break

    # ========== 加载最优模型并保存为最终模型 ==========
    print(f"\nLoading best model from Epoch {best_epoch} (Weighted F1: {best_weighted_f1:.4f}, Macro F1: {best_macro_f1:.4f})")
    model.load_state_dict(torch.load(best_model_path))
    torch.save(model.state_dict(), conf.model_save_path)  # 覆盖保存为最终模型
    print(f"Final model saved as {conf.model_save_path}")


if __name__ == "__main__":
    train_main()
