# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel


class BertMultiTaskClassifier(nn.Module):
    def __init__(self, model_name, num_sentiment_classes, num_warning_classes,
                 sentiment_weight=None, warning_weight=None, focal_gamma=2.0):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name, weights_only=False)
        self.dropout = nn.Dropout(0.1)
        self.sentiment_classifier = nn.Linear(self.bert.config.hidden_size, num_sentiment_classes)
        self.warning_classifier = nn.Linear(self.bert.config.hidden_size, num_warning_classes)
        self.focal_gamma = focal_gamma
        # 权重：可为 None 或 tensor
        self.sentiment_weight = sentiment_weight
        self.warning_weight = warning_weight

    def forward(self, input_ids, attention_mask, sentiment_labels=None, warning_labels=None):
        outputs = self.bert(input_ids, attention_mask=attention_mask)
        # 使用 [CLS] token 而非 pooler_output
        # hfl/rbt3 是 RoBERTa 架构，无 NSP 任务，pooler 层是随机初始化的
        pooled = outputs.last_hidden_state[:, 0, :]  # [batch, hidden]
        pooled = self.dropout(pooled)
        sent_logits = self.sentiment_classifier(pooled)
        warn_logits = self.warning_classifier(pooled)

        loss = None
        if sentiment_labels is not None and warning_labels is not None:
            loss_sent = self.focal_loss(sent_logits, sentiment_labels, self.sentiment_weight)
            loss_warn = self.focal_loss(warn_logits, warning_labels, self.warning_weight)
            loss = loss_sent + loss_warn  # 可加权重系数
        return {'loss': loss, 'sent_logits': sent_logits, 'warn_logits': warn_logits}

    def focal_loss(self, logits, targets, weight=None):
        """Focal Loss: 通过降低易分类样本的权重来聚焦难分类样本"""
        ce = F.cross_entropy(logits, targets, weight=weight, reduction='none')
        pt = torch.exp(-ce)
        focal = (1 - pt) ** self.focal_gamma * ce
        return focal.mean()
