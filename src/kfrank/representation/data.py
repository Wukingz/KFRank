import os
import warnings
import re
import numpy as np
import torch
import pandas as pd

all_train_releases = {'activemq': 'activemq-5.0.0', 'camel': 'camel-1.4.0', 'derby': 'derby-10.2.1.6',
                      'groovy': 'groovy-1_5_7', 'hbase': 'hbase-0.94.0', 'hive': 'hive-0.9.0',
                      'jruby': 'jruby-1.1', 'lucene': 'lucene-2.3.0', 'wicket': 'wicket-1.3.0-incubating-beta-1'}

all_eval_releases = {'activemq': ['activemq-5.1.0', 'activemq-5.2.0', 'activemq-5.3.0', 'activemq-5.8.0'],
                     'camel': ['camel-2.9.0', 'camel-2.10.0', 'camel-2.11.0'],
                     'derby': ['derby-10.3.1.4', 'derby-10.5.1.1'],
                     'groovy': ['groovy-1_6_BETA_1', 'groovy-1_6_BETA_2'],
                     'hbase': ['hbase-0.95.0', 'hbase-0.95.2'], 'hive': ['hive-0.10.0', 'hive-0.12.0'],
                     'jruby': ['jruby-1.4.0', 'jruby-1.5.0', 'jruby-1.7.0.preview1'],
                     'lucene': ['lucene-2.9.0', 'lucene-3.0.0', 'lucene-3.1'],
                     'wicket': ['wicket-1.3.0-beta2', 'wicket-1.5.3']}

all_releases = {'activemq': ['activemq-5.0.0', 'activemq-5.1.0', 'activemq-5.2.0', 'activemq-5.3.0', 'activemq-5.8.0'],
                'camel': ['camel-1.4.0', 'camel-2.9.0', 'camel-2.10.0', 'camel-2.11.0'],
                'derby': ['derby-10.2.1.6', 'derby-10.3.1.4', 'derby-10.5.1.1'],
                'groovy': ['groovy-1_5_7', 'groovy-1_6_BETA_1', 'groovy-1_6_BETA_2'],
                'hbase': ['hbase-0.94.0', 'hbase-0.95.0', 'hbase-0.95.2'],
                'hive': ['hive-0.9.0', 'hive-0.10.0', 'hive-0.12.0'],
                'jruby': ['jruby-1.1', 'jruby-1.4.0', 'jruby-1.5.0', 'jruby-1.7.0.preview1'],
                'lucene': ['lucene-2.3.0', 'lucene-2.9.0', 'lucene-3.0.0', 'lucene-3.1'],
                'wicket': ['wicket-1.3.0-incubating-beta-1', 'wicket-1.3.0-beta2', 'wicket-1.5.3']}



data_root = os.environ.get("KFRANK_DATA_ROOT", "datasets")
file_lvl_gt = os.path.join(data_root, "preprocessed_data")


def get_df(rel, is_baseline=True):
    """Load one preprocessed release from ``KFRANK_DATA_ROOT``.

    ``is_baseline`` is retained for compatibility with the original scripts;
    both modes now use the same explicit data root.
    """
    df = pd.read_csv(os.path.join(file_lvl_gt, rel + ".csv"))

    df = df.fillna('')

    df = df[df['is_test_file'] == False]
    return df


def prepare_code2d(code_list, to_lowercase=False):
    code2d = []
    for c in code_list:
        c = re.sub('\\s+', ' ', c)
        if to_lowercase:
            c = c.lower()
        token_list = c.strip().split()
        code2d.append(token_list)
    return code2d


def get_code3d_and_label(df, to_lowercase=False, max_sent_length=None):
    """
    get_code3d_label_and_graph
    """
    code3d = []
    all_file_label = []

    for filename, group_df in df.groupby('filename'):
        group_df = group_df[group_df['code_line'].ne('')]
        if group_df.empty:
            continue

        # 文件级标签
        file_label_series = pd.to_numeric(group_df['file-label'], errors='coerce').fillna(0).astype(int)
        file_label = int(file_label_series.iloc[0])

        code = list(group_df['code_line'])

        if max_sent_length:
            code2d = prepare_code2d(code, to_lowercase)[:max_sent_length]
        else:
            code2d = prepare_code2d(code, to_lowercase)

        code3d.append(code2d)
        all_file_label.append(file_label)

    return code3d, all_file_label


# ==================== 加载图结构 ====================

def load_graph_for_file(dataset_name, rel, filename, num_nodes):
    """
    dataset_name: 如 'activemq'
    rel:         具体 release 名，例如 'activemq-5.0.0'
    filename:    DataFrame 里的 filename 列，例如 'org/apache/foo/Bar.java'
    num_nodes:   该文件中的代码行数（节点数）

    图文件放在:
        datasets/sourcecode/{dataset_name}/{rel}/{filename去掉.java}_pdg.txt
        datasets/sourcecode/{dataset_name}/{rel}/{filename去掉.java}_label.txt

    返回:
        edge_index: (2, E) LongTensor
        edge_type:  (E,)   LongTensor, 0 reserved for self-loops, 1 dotted, 2 solid
    """
    rel_dir = os.path.join(data_root, "sourcecode", dataset_name, rel)

    base, _ = os.path.splitext(filename)
    pdg_path = os.path.join(rel_dir, base + "_pdg.txt")
    label_path = os.path.join(rel_dir, base + "_label.txt")

    missing = [path for path in (pdg_path, label_path) if not os.path.isfile(path)]
    if missing:
        warnings.warn(
            f"Missing graph input for {rel}/{filename}: {', '.join(missing)}. "
            "Using an empty graph. Run extract_pdg and convert_pdg to restore the inputs.",
            RuntimeWarning, stacklevel=2,
        )
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_type = torch.zeros((0,), dtype=torch.long)
        return edge_index, edge_type

    edges = []
    with open(pdg_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 2:
                raise ValueError(f"Invalid edge in {pdg_path}: {line!r}")
            s, t = map(int, parts)
            s -= 1
            t -= 1
            edges.append((s, t))

    edge_types = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = int(line)
            edge_types.append(r)

    if len(edges) != len(edge_types):
        raise ValueError(f"Edge and relation counts differ for {pdg_path}")

    filtered_edges = []
    filtered_types = []
    for (s, t), r in zip(edges, edge_types):
        if 0 <= s < num_nodes and 0 <= t < num_nodes:
            filtered_edges.append((s, t))
            filtered_types.append(r)

    if len(filtered_edges) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_type = torch.zeros((0,), dtype=torch.long)
        return edge_index, edge_type

    src = torch.tensor([e[0] for e in filtered_edges], dtype=torch.long)
    dst = torch.tensor([e[1] for e in filtered_edges], dtype=torch.long)
    edge_index = torch.stack([src, dst], dim=0)
    edge_type = torch.tensor(filtered_types, dtype=torch.long)

    return edge_index, edge_type


def get_code3d_label_and_graph(df, dataset_name, rel,
                               to_lowercase=False, max_sent_length=None):
    """
    - 读取文件级标签 file-label 列 (0/1)
    - 读取行级标签 line-label 列 (0/1)
    - 同时返回图结构

    返回:
        code3d:          List[List[List[str]]]
        all_file_label:  List[int]，文件级 0/1
        all_line_labels: List[List[int]]，每个文件一串行级 0/1 标签
        edge_index_list: List[LongTensor(2, E_i)]
        edge_type_list:  List[LongTensor(E_i,)]
    """
    code3d = []
    all_file_label = []
    all_line_labels = []
    edge_index_list = []
    edge_type_list = []

    for filename, group_df in df.groupby('filename'):
        # 去掉空行
        group_df = group_df[group_df['code_line'].ne('')]
        if group_df.empty:
            continue

        # 文件级标签：假定 file-label 可转为数值 0/1
        file_label_series = pd.to_numeric(group_df['file-label'], errors='coerce').fillna(0).astype(int)
        file_label = int(file_label_series.iloc[0])

        # 代码行与行级标签
        code_lines = list(group_df['code_line'])

        # 行级标签：line-label 列，转为 0/1
        line_label_series = pd.to_numeric(group_df['line-label'], errors='coerce').fillna(0).astype(int)

        if max_sent_length:
            code2d_full = prepare_code2d(code_lines, to_lowercase)
            code2d = code2d_full[:max_sent_length]
            valid_len = len(code2d)
            line_labels = line_label_series.iloc[:valid_len].tolist()
        else:
            code2d = prepare_code2d(code_lines, to_lowercase)
            valid_len = len(code2d)
            line_labels = line_label_series.iloc[:valid_len].tolist()

        num_nodes = len(code2d)

        edge_index, edge_type = load_graph_for_file(
            dataset_name=dataset_name,
            rel=rel,
            filename=filename,
            num_nodes=num_nodes
        )

        code3d.append(code2d)
        all_file_label.append(file_label)
        all_line_labels.append(line_labels)
        edge_index_list.append(edge_index)
        edge_type_list.append(edge_type)

    return code3d, all_file_label, all_line_labels, edge_index_list, edge_type_list

def get_loss_weight(labels, weight_dict):
    label_list = labels.reshape(-1).tolist()
    weight_list = []
    for lab in label_list:
        if lab == 0:
            weight_list.append(weight_dict['clean'])
        else:
            weight_list.append(weight_dict['defect'])
    weight_tensor = torch.tensor(weight_list).reshape(-1, 1)
    return weight_tensor

# ============== 新的行级指标：按文件计算，再求平均 ==============

def compute_line_level_effort_recall_per_file(scores_list,
                                              labels_list,
                                              file_probs,
                                              file_labels,
                                              top_loc_ratio=0.2,
                                              target_recall=0.2,
                                              prob_thresh=0.5):
    """
    按文件逐个计算 Recall@TopK%LOC 和 Effort@TopK%Recall，然后对符合条件的文件求平均。

    条件：只对满足以下条件的文件计算行级指标：
        1）真实文件标签 file_label == 1  (缺陷文件)
        2）预测文件概率 file_prob >= prob_thresh  (被模型预测为缺陷)

    参数：
        scores_list : List[np.ndarray]，每个元素为该文件每行的分数（logit）
        labels_list : List[np.ndarray]，每个元素为该文件每行的 0/1 标签
        file_probs  : 1D np.ndarray，长度 = 文件数，每个文件的预测缺陷概率
        file_labels : 1D np.ndarray，长度 = 文件数，每个文件的真实 0/1 标签
        top_loc_ratio : Recall@TopK%LOC 中的 K 比例（例如 0.2）
        target_recall : Effort@TopK%Recall 中的目标召回率（例如 0.2）
        prob_thresh   : 将文件视为“预测为缺陷”的概率阈值

    返回：
        mean_recall, mean_effort
        如果没有任何文件满足条件，则返回 (0.0, 0.0)
    """
    assert len(scores_list) == len(labels_list) == len(file_probs) == len(file_labels)
    num_files = len(scores_list)

    per_file_recalls = []
    per_file_efforts = []

    for i in range(num_files):
        if file_labels[i] != 1:
            continue  # 只关注真实为缺陷的文件
        if file_probs[i] < prob_thresh:
            continue  # 只关注被模型预测为缺陷的文件

        scores = np.asarray(scores_list[i]).reshape(-1)
        labels = np.asarray(labels_list[i]).reshape(-1)

        if scores.size == 0 or labels.size == 0:
            continue
        labels_bin = (labels > 0.5).astype(int)
        total_bugs = labels_bin.sum()
        total_loc = float(labels_bin.shape[0])

        if total_bugs == 0:
            # 行级没有任何正例行，此时行级指标对这个文件无意义，跳过
            continue

        # 根据预测分数从大到小排序
        order = np.argsort(-scores, kind="stable")
        sorted_labels = labels_bin[order]

        # ---- 单文件的 Recall@TopK%LOC ----
        k_loc = max(1, int(np.ceil(top_loc_ratio * total_loc)))
        found_bugs = sorted_labels[:k_loc].sum()
        recall_at_top_loc = found_bugs / total_bugs

        # ---- 单文件的 Effort@TopK%Recall ----
        target_bugs = max(1, int(np.ceil(target_recall * total_bugs)))
        cum_bugs = np.cumsum(sorted_labels)
        idx = np.searchsorted(cum_bugs, target_bugs, side='left')
        if idx >= len(sorted_labels):
            idx = len(sorted_labels) - 1
        effort_at_target_recall = float(idx + 1) / total_loc

        per_file_recalls.append(recall_at_top_loc)
        per_file_efforts.append(effort_at_target_recall)

    if len(per_file_recalls) == 0:
        return 0.0, 0.0

    mean_recall = float(np.mean(per_file_recalls))
    mean_effort = float(np.mean(per_file_efforts))
    return mean_recall, mean_effort
