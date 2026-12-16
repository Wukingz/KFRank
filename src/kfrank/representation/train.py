import copy
import os, argparse
import random
import pandas as pd
import numpy as np
import torch
import torch.optim as optim
from sklearn.utils import compute_class_weight
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
from .model import *
from .data import *


class InputFeatures(object):
    def __init__(self, input_ids, file_label, line_labels, edge_index, edge_type):
        """
        input_ids : List[List[int]]  (num_lines, block_size)
        file_label: float (0/1)
        line_labels: List[int]      (num_lines,) 行级 0/1 标签
        edge_index: LongTensor(2, E)
        edge_type : LongTensor(E,)
        """
        self.input_ids = input_ids
        self.file_label = file_label
        self.line_labels = line_labels
        self.edge_index = edge_index
        self.edge_type = edge_type


class TextDataset(Dataset):
    def __init__(self, tokenizer, args, datasets, file_labels,
                 line_labels_list, edge_index_list, edge_type_list):
        """
        datasets         : List[code2d]           每个元素是该文件的行 token 列表
        file_labels      : List[int]              文件级 0/1
        line_labels_list : List[List[int]]        每个文件一串行级 0/1
        edge_index_list  : List[LongTensor(2, E_i)]
        edge_type_list   : List[LongTensor(E_i,)]
        """
        assert len(datasets) == len(file_labels) == len(line_labels_list) == len(edge_index_list) == len(edge_type_list)

        self.examples = []
        file_labels = torch.FloatTensor(file_labels)

        for i in range(len(datasets)):
            dataset = datasets[i]
            f_label = file_labels[i]
            l_labels = line_labels_list[i]
            edge_index = edge_index_list[i]
            edge_type = edge_type_list[i]

            # 把每一行的 token 列表转换成 CodeBERT 需要的 ids
            dataset_ids = [convert_examples_to_features(item, tokenizer, args)
                           for item in dataset]

            self.examples.append(
                InputFeatures(dataset_ids, f_label, l_labels, edge_index, edge_type)
            )

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        feat = self.examples[i]
        return (
            torch.tensor(feat.input_ids, dtype=torch.long),             # (num_lines, block_size)
            float(feat.file_label),                                     # 标量 0/1
            torch.tensor(feat.line_labels, dtype=torch.float32),        # (num_lines,)
            feat.edge_index,
            feat.edge_type
        )


def convert_examples_to_features(item, tokenizer, args):
    code = ' '.join(item)
    code_tokens = tokenizer.tokenize(code)[:args.block_size - 2]
    source_tokens = [tokenizer.cls_token] + code_tokens + [tokenizer.sep_token]
    source_ids = tokenizer.convert_tokens_to_ids(source_tokens)
    padding_length = args.block_size - len(source_ids)
    source_ids += [tokenizer.pad_token_id] * padding_length
    return source_ids


def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def collate_fn(batch):
    # 直接把每个文件的数据组成 list 返回
    file_data = [data_tuple for data_tuple in batch]
    return file_data

def load_encoder(args):
    from transformers import RobertaConfig, RobertaModel, RobertaTokenizer

    MODEL_CLASSES = {'roberta': (RobertaConfig, RobertaModel, RobertaTokenizer)}
    config_class, model_class, tokenizer_class = MODEL_CLASSES[args.model_type]
    config = config_class.from_pretrained(
        args.config_name if args.config_name else args.model_name_or_path,
        cache_dir=args.cache_dir if args.cache_dir else None
    )
    tokenizer = tokenizer_class.from_pretrained(
        args.tokenizer_name,
        do_lower_case=args.do_lower_case,
        cache_dir=args.cache_dir if args.cache_dir else None
    )

    if args.block_size <= 0:
        args.block_size = tokenizer.model_max_length
    args.block_size = min(args.block_size, tokenizer.model_max_length)

    if args.model_name_or_path:
        codebert = model_class.from_pretrained(
            args.model_name_or_path,
            from_tf=bool('.ckpt' in args.model_name_or_path),
            config=config,
            cache_dir=args.cache_dir if args.cache_dir else None
        )
    else:
        codebert = model_class(config)

    return tokenizer, codebert


def train_model(args, dataset_name, progress=None):
    if progress is None:
        from tqdm import tqdm as progress
    if args.num_relations < 3:
        raise ValueError("The graph export requires relation slots 0, 1 and 2.")

    actual_save_model_dir = args.save_model_dir + dataset_name + '/'
    set_seed(args.seed)
    if not os.path.exists(actual_save_model_dir):
        os.makedirs(actual_save_model_dir)

    if not os.path.exists(args.loss_dir):
        os.makedirs(args.loss_dir)

    # 选择当前数据集对应的训练 / 验证 release
    train_rel = all_train_releases[dataset_name]
    valid_rel = all_eval_releases[dataset_name][0]

    train_df = get_df(train_rel)
    valid_df = get_df(valid_rel)

    # ========= 同时加载代码、文件级标签、行级标签和图结构 =========
    train_code3d, train_file_label, train_line_labels, \
        train_edge_index_list, train_edge_type_list = \
        get_code3d_label_and_graph(
            train_df, dataset_name, train_rel,
            to_lowercase=True, max_sent_length=args.max_train_LOC
        )

    valid_code3d, valid_file_label, valid_line_labels, \
        valid_edge_index_list, valid_edge_type_list = \
        get_code3d_label_and_graph(
            valid_df, dataset_name, valid_rel,
            to_lowercase=True, max_sent_length=args.max_train_LOC
        )

    # 加权 loss 处理类别不平衡（文件级）
    sample_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_file_label),
        y=train_file_label
    )
    weight_dict = {
        'defect': np.max(sample_weights),
        'clean': np.min(sample_weights)
    }
    # ========= 统计行级正负样本，用于 BCE pos_weight =========
    line_pos_cnt, line_neg_cnt = 0, 0
    for labs in train_line_labels:
        arr = np.asarray(labs)
        line_pos_cnt += int((arr > 0.5).sum())
        line_neg_cnt += int((arr <= 0.5).sum())
    if line_pos_cnt == 0:
        line_pos_weight = 1.0
    else:
        line_pos_weight = line_neg_cnt / float(line_pos_cnt)
    print(f"[Line-level stats] pos={line_pos_cnt}, neg={line_neg_cnt}, pos_weight={line_pos_weight:.4f}")

    # ------------------------------------------------------------------
    # load the pre-trained CodeBERT model
    # ------------------------------------------------------------------
    tokenizer, codebert = load_encoder(args)
    codebert.requires_grad_(False)

    # ------------------------------------------------------------------
    # 使用多关系 GGNN 的 LineCodeGSeq 模型
    # ------------------------------------------------------------------
    model = LineCodeGSeq(
        embed_dim=args.embed_dim,
        ggnn_hidden_dim=args.embed_dim,
        bafn_output_dim=args.bafn_hidden_dim,
        dropout=args.dropout,
        device=args.device,
        num_relations=args.num_relations,
        ggnn_layers=args.ggnn_layers,
        gru_hidden_dim=args.gru_hidden_dim,
        gru_num_layers=args.gru_num_layers
    )
    mtl = MultiTaskLoss(num_tasks=2).to(args.device)
    codebert.to(args.device)
    model.to(args.device)

    # 数据集封装
    x_train_vec = TextDataset(
        tokenizer, args,
        train_code3d, train_file_label,
        train_line_labels,
        train_edge_index_list, train_edge_type_list
    )
    x_valid_vec = TextDataset(
        tokenizer, args,
        valid_code3d, valid_file_label,
        valid_line_labels,
        valid_edge_index_list, valid_edge_type_list
    )

    train_dl = DataLoader(
        x_train_vec, shuffle=True, batch_size=args.batch_size,
        drop_last=True, collate_fn=collate_fn
    )
    valid_dl = DataLoader(
        x_valid_vec, shuffle=False, batch_size=args.batch_size,
        drop_last=False, collate_fn=collate_fn
    )

    # ---------------- 优化器：分组学习率 ----------------
    optimizer = optim.AdamW(
        [
            {"params": model.parameters(), "lr": args.lr_model},
            {"params": mtl.parameters(), "lr": args.lr_mlt}
        ],
        weight_decay=args.weight_decay
    )
    # 文件级 BCE loss
    file_criterion = torch.nn.BCEWithLogitsLoss()
    # 行级 BCE loss，使用 pos_weight 处理类别不平衡
    line_pos_weight_tensor = torch.tensor(line_pos_weight, dtype=torch.float32).to(args.device)
    line_criterion = torch.nn.BCEWithLogitsLoss(pos_weight=line_pos_weight_tensor)

    sig = torch.nn.Sigmoid()

    best_loss = float("inf")
    checkpoint = None

    train_loss_all_epochs = []
    val_loss_all_epochs = []
    val_auc_all_epochs = []
    val_recall20loc_all_epochs = []
    val_effort20recall_all_epochs = []

    model.zero_grad()
    for epoch in range(1, args.num_epochs + 1):
        train_losses = []
        val_losses = []

        codebert.eval()
        model.train()

        # ----------------- training -----------------
        for step, batch in progress(enumerate(train_dl), total=len(train_dl), desc='Train Loop'):
            # batch 是一个 list，元素为: (input_ids, file_label, line_labels, edge_index, edge_type)
            inputs = [item[0] for item in batch]
            file_labels_batch = [item[1] for item in batch]
            line_labels_batch = [item[2] for item in batch]
            edge_index_batch = [item[3] for item in batch]
            edge_type_batch = [item[4] for item in batch]

            labels = torch.tensor(file_labels_batch, dtype=torch.float32)

            # 使用 CodeBERT 获取每行语义向量
            cov_inputs = []
            with torch.no_grad():
                for item_ids in inputs:
                    item_ids = item_ids.to(args.device)               # (L, block_size)
                    attention_mask = item_ids.ne(tokenizer.pad_token_id)
                    outputs = codebert(item_ids, attention_mask=attention_mask)
                    pooled = outputs.last_hidden_state[:, 0, :]       # (L, embed_dim)
                    cov_inputs.append(pooled)

            # 文件级 loss 的样本权重
            weight_tensor = get_loss_weight(labels, weight_dict)
            file_criterion.weight = weight_tensor.to(args.device)

            file_logits, line_logits = model(cov_inputs, edge_index_batch, edge_type_batch)
            # file_logits: (batch, 1)
            # line_logits: (batch, L_max)

            file_loss = file_criterion(
                file_logits,
                labels.reshape(args.batch_size, 1).to(args.device)
            )

            # ----------------- 行级 BCE 损失 -----------------
            all_line_logits = []
            all_line_labels = []

            for i in range(len(labels)):
                line_label_i = line_labels_batch[i].to(args.device).float()   # (num_lines_i,)
                logits_i = line_logits[i].to(args.device).view(-1)            # (L_max,)

                # 对齐长度
                valid_len = min(logits_i.size(0), line_label_i.size(0))
                if valid_len == 0:
                    continue

                all_line_logits.append(logits_i[:valid_len])
                all_line_labels.append(line_label_i[:valid_len])

            if len(all_line_logits) > 0:
                all_line_logits = torch.cat(all_line_logits, dim=0)   # (N_lines_batch,)
                all_line_labels = torch.cat(all_line_labels, dim=0)   # (N_lines_batch,)
                line_loss = line_criterion(all_line_logits, all_line_labels)
            else:
                line_loss = torch.tensor(0.0, device=args.device)

            # 文件级 + 行级 损失加权
            loss = mtl(file_loss, line_loss)

            train_losses.append(loss.item())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()),
                args.max_grad_norm
            )
            optimizer.step()
            optimizer.zero_grad()

        train_loss_all_epochs.append(np.mean(train_losses))

        # ----------------- validation -----------------
        outputs_list = []
        outputs_labels = []

        # 用于“按文件”计算行级指标
        all_line_scores_epoch = []   # List[np.ndarray]，每个元素是一个文件的所有行分数
        all_line_labels_epoch = []   # List[np.ndarray]，对应行级标签
        all_file_probs_epoch = []    # List[float]，每个文件的预测缺陷概率
        all_file_labels_epoch = []   # List[int]  ，每个文件的真实 0/1 标签

        with torch.no_grad():
            file_criterion.weight = None
            model.eval()
            codebert.eval()

            for step, batch in progress(enumerate(valid_dl), total=len(valid_dl), desc='Valid Loop'):
                inputs = [item[0] for item in batch]
                file_labels_batch = [item[1] for item in batch]
                line_labels_batch = [item[2] for item in batch]
                edge_index_batch = [item[3] for item in batch]
                edge_type_batch = [item[4] for item in batch]

                labels = torch.tensor(file_labels_batch, dtype=torch.float32)

                cov_inputs = []
                for item_ids in inputs:
                    item_ids = item_ids.to(args.device)
                    attention_mask = item_ids.ne(tokenizer.pad_token_id)
                    outputs_cb = codebert(item_ids, attention_mask=attention_mask)
                    pooled = outputs_cb.last_hidden_state[:, 0, :]
                    cov_inputs.append(pooled)

                file_logits, line_logits = model(cov_inputs, edge_index_batch, edge_type_batch)

                file_probs = sig(file_logits).view(-1)        # (batch,)
                outputs_list.append(file_probs.detach().cpu())
                outputs_labels.append(labels)

                # 逐文件收集行级分数 / 标签，以及文件级预测概率 / 真实标签
                for i in range(len(labels)):
                    all_file_probs_epoch.append(file_probs[i].item())
                    all_file_labels_epoch.append(labels[i].item())

                    line_label_i = line_labels_batch[i].float()           # CPU tensor
                    logits_i = line_logits[i].view(-1).detach().cpu()     # 转到 CPU
                    valid_len = min(logits_i.size(0), line_label_i.size(0))
                    scores_np = logits_i[:valid_len].numpy()
                    labels_np = line_label_i[:valid_len].numpy()
                    all_line_scores_epoch.append(scores_np)
                    all_line_labels_epoch.append(labels_np)

                file_loss = file_criterion(
                    file_logits,
                    labels.reshape(len(labels), 1).to(args.device)
                )

                # 行级 BCE 损失（仅用于验证 loss 统计）
                all_line_logits = []
                all_line_labels = []
                for i in range(len(labels)):
                    line_label_i = line_labels_batch[i].to(args.device).float()
                    logits_i = line_logits[i].to(args.device).view(-1)
                    valid_len = min(logits_i.size(0), line_label_i.size(0))
                    if valid_len == 0:
                        continue
                    all_line_logits.append(logits_i[:valid_len])
                    all_line_labels.append(line_label_i[:valid_len])

                if len(all_line_logits) > 0:
                    all_line_logits = torch.cat(all_line_logits, dim=0)
                    all_line_labels = torch.cat(all_line_labels, dim=0)
                    line_loss = line_criterion(all_line_logits, all_line_labels)
                else:
                    line_loss = torch.tensor(0.0, device=args.device)

                val_loss = mtl(file_loss, line_loss)
                val_losses.append(val_loss.item())

        valid_loss = float(np.mean(val_losses))
        val_loss_all_epochs.append(valid_loss)

        # -------- 文件级 AUC --------
        y_prob = torch.cat(outputs_list)
        y_gt = torch.cat(outputs_labels)
        valid_auc = (float(roc_auc_score(y_gt.numpy(), y_prob.numpy()))
                     if y_gt.unique().numel() > 1 else float("nan"))
        val_auc_all_epochs.append(valid_auc)

        # -------- 行级 Effort@Top20%Recall & Recall@Top20%LOC（按文件平均） --------
        file_probs_arr = np.array(all_file_probs_epoch, dtype=float)
        file_labels_arr = np.array(all_file_labels_epoch, dtype=int)

        recall_20_loc, effort_20_recall = compute_line_level_effort_recall_per_file(
            all_line_scores_epoch,
            all_line_labels_epoch,
            file_probs_arr,
            file_labels_arr,
            top_loc_ratio=args.metric_topk_loc,
            target_recall=args.metric_target_recall,
            prob_thresh=args.file_pred_thresh
        )
        val_recall20loc_all_epochs.append(recall_20_loc)
        val_effort20recall_all_epochs.append(effort_20_recall)

        # Keep the earliest minimum of the joint validation loss. Copy the
        # entire epoch together, including optimizer slots and task weights.
        if np.isfinite(valid_loss) and valid_loss < best_loss:
            best_loss = valid_loss
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": {k: v.detach().to("cpu", copy=True)
                                     for k, v in model.state_dict().items()},
                "mtl_state_dict": copy.deepcopy(mtl.state_dict()),
                "optimizer_state_dict": copy.deepcopy(optimizer.state_dict()),
                "best_valid_loss": best_loss,
                "best_auc": valid_auc,
                "best_recall": float(recall_20_loc),
                "best_effort": float(effort_20_recall),
            }

        print(
            f'Training Epoch {epoch} | '
            f'train_loss={np.mean(train_losses):.6f}'
        )
        print(
            f'Validation Epoch {epoch} | '
            f'val_loss={np.mean(val_losses):.6f} | '
            f'AUC={valid_auc:.6f} | '
            f'Recall@{int(args.metric_topk_loc*100)}%LOC={recall_20_loc:.4f} | '
            f'Effort@{int(args.metric_target_recall*100)}%Recall={effort_20_recall:.4f}'
        )

    # =================== 训练结束后：保存最佳模型到磁盘 ===================
    print('The training step of ' + dataset_name + ' is finished!')
    checkpoint_path = actual_save_model_dir + 'best_model.pth'
    if checkpoint is None:
        raise RuntimeError("No finite validation loss. No checkpoint saved.")
    torch.save(checkpoint, checkpoint_path)
    print(f"Best model saved to {checkpoint_path} "
          f"(epoch {checkpoint['epoch']}, val_loss={best_loss:.6f}, "
          f"AUC={checkpoint['best_auc']:.6f}, "
          f"Recall@{int(args.metric_topk_loc*100)}%LOC={checkpoint['best_recall']:.4f}, "
          f"Effort@{int(args.metric_target_recall*100)}%Recall={checkpoint['best_effort']:.4f})")

    # =================== 保存 loss / AUC / 行级指标 记录 ===================
    loss_df = pd.DataFrame()
    loss_df['epoch'] = np.arange(1, len(train_loss_all_epochs) + 1)
    loss_df['train_loss'] = train_loss_all_epochs
    loss_df['valid_loss'] = val_loss_all_epochs
    loss_df['valid_auc'] = val_auc_all_epochs
    loss_df['valid_recall_at_20_loc'] = val_recall20loc_all_epochs
    loss_df['valid_effort_at_20_recall'] = val_effort20recall_all_epochs
    loss_df.to_csv(args.loss_dir + dataset_name + '-loss_record.csv', index=False)


def main():
    arg = argparse.ArgumentParser()

    arg.add_argument('-file_lvl_gt', type=str, default='datasets/preprocessed_data/',
                     help='the directory of preprocessed data')
    arg.add_argument('-save_model_dir', type=str, default='output/model/LineCodeGSeq/',
                     help='the save directory of model')
    arg.add_argument('-loss_dir', type=str, default='output/loss/LineCodeGSeq/',
                     help='the loss directory of model')

    arg.add_argument('-batch_size', type=int, default=16)
    arg.add_argument('-num_epochs', type=int, default=10)
    arg.add_argument('-embed_dim', type=int, default=768)
    arg.add_argument('-gru_hidden_dim', type=int, default=384,
                     help='Bi-GRU hidden size for sequential context')
    arg.add_argument('-gru_num_layers', type=int, default=1,
                     help='Number of Bi-GRU layers')
    arg.add_argument('-num_relations', type=int, default=3,
                     help='Relation slots: 0 reserved, 1 dotted, 2 solid')
    arg.add_argument('-ggnn_layers', type=int, default=1,
                     help='Number of GGNN layers')
    arg.add_argument('-bafn_hidden_dim', type=int, default=512,
                     help='用于行级 MLP 的隐藏维度')
    arg.add_argument('-max_grad_norm', type=int, default=5)
    arg.add_argument('-max_train_LOC', type=int, default=1200)
    arg.add_argument('-use_layer_norm', type=bool, default=True)
    arg.add_argument('-dropout', type=float, default=0.3)
    arg.add_argument('-seed', type=int, default=0)
    arg.add_argument('-weight_decay', type=float, default=0.01)

    # ★ 分组学习率参数
    arg.add_argument('-lr_model', type=float, default=2e-4,
                     help='learning rate for GGNN+BiGRU+MLP')
    arg.add_argument('-lr_mlt', type=float, default=2e-3,
                     help='learning rate for GGNN+BiGRU+MLP')
    # 行级损失的权重和平衡参数
    arg.add_argument('-k', type=float, default=0.3,
                     help='balance hyperparameter for line-level loss (0~1)')

    # 行级评估指标参数（默认都是 20%）
    arg.add_argument('-metric_topk_loc', type=float, default=0.2,
                     help='Top LOC ratio for Recall@TopK%%LOC (default 0.2 = 20%%)')
    arg.add_argument('-metric_target_recall', type=float, default=0.2,
                     help='Target recall for Effort@TopK%%Recall (default 0.2 = 20%%)')

    # 文件被预测为缺陷的概率阈值（用于筛选文件计算行级指标）
    arg.add_argument('-file_pred_thresh', type=float, default=0.5,
                     help='threshold on file-level probability to consider a file as defective for line-level metrics')

    arg.add_argument('-model_type', type=str, default='roberta',
                     help='token embedding model type')
    arg.add_argument('-model_name_or_path', type=str, default='microsoft/codebert-base',
                     help='CodeBERT checkpoint')
    arg.add_argument('-tokenizer_name', type=str, default='microsoft/codebert-base')
    arg.add_argument('-config_name', type=str, default=None,
                     help='optional pretrained config name or path if not the same as model_name_or_path')
    arg.add_argument('-cache_dir', type=str, default=None)
    arg.add_argument('-block_size', type=int, default=75)
    arg.add_argument('-do_lower_case', action='store_true')
    args = arg.parse_args()
    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    dataset_names = list(all_releases.keys())
    for dataset_name in dataset_names:
        train_model(args, dataset_name)


if __name__ == "__main__":
    main()
