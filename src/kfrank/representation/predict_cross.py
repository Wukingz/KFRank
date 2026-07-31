import os, argparse
import random
import numpy as np
import torch
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaConfig, RobertaTokenizer, RobertaModel
from .model import LineCodeGSeq
from .data import *
import pandas as pd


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
    def __init__(self, tokenizer, args, datasets, file_labels, line_labels_list, edge_index_list, edge_type_list):
        self.examples = []
        file_labels = torch.FloatTensor(file_labels)

        for i in range(len(datasets)):
            dataset = datasets[i]
            f_label = file_labels[i]
            l_labels = line_labels_list[i]
            edge_index = edge_index_list[i]
            edge_type = edge_type_list[i]

            # 转换 Token
            dataset_ids = [convert_examples_to_features(item, tokenizer, args) for item in dataset]

            self.examples.append(
                InputFeatures(dataset_ids, f_label, l_labels, edge_index, edge_type)
            )

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        feat = self.examples[i]
        return (
            torch.tensor(feat.input_ids, dtype=torch.long),         # (num_lines, block_size)
            float(feat.file_label),                                 # float
            torch.tensor(feat.line_labels, dtype=torch.float32),    # (num_lines,)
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


def predict_defective_files_in_releases(args, dataset_name, all_eval_rels_cross_projects):
    actual_save_model_dir = args.save_model_dir + dataset_name + '/'
    actual_prediction_dir = args.prediction_dir + dataset_name + '/'

    if not os.path.exists(actual_prediction_dir):
        os.makedirs(actual_prediction_dir)

    train_rel = all_train_releases[dataset_name]
    test_rel = all_eval_rels_cross_projects[dataset_name]

    # ------------------------------------------------------------------
    # Load the pre-trained CodeBERT model
    # ------------------------------------------------------------------
    MODEL_CLASSES = {'roberta': (RobertaConfig, RobertaModel, RobertaTokenizer)}
    config_class, model_class, tokenizer_class = MODEL_CLASSES[args.model_type]
    config = config_class.from_pretrained(args.config_name if args.config_name else args.model_name_or_path,
                                          cache_dir=args.cache_dir if args.cache_dir else None)
    tokenizer = tokenizer_class.from_pretrained(args.tokenizer_name,
                                                do_lower_case=args.do_lower_case,
                                                cache_dir=args.cache_dir if args.cache_dir else None)
    if args.block_size <= 0:
        args.block_size = tokenizer.model_max_length
    args.block_size = min(args.block_size, tokenizer.model_max_length)

    if args.model_name_or_path:
        codebert = model_class.from_pretrained(args.model_name_or_path,
                                               from_tf=bool('.ckpt' in args.model_name_or_path),
                                               config=config,
                                               cache_dir=args.cache_dir if args.cache_dir else None)
    else:
        codebert = model_class(config)

    # ------------------------------------------------------------------
    # Load LineCodeGSeq model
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

    # Load Checkpoint
    checkpoint_path = actual_save_model_dir + 'best_model.pth'
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found at {checkpoint_path}, skipping {dataset_name}...")
        return

    checkpoint = torch.load(checkpoint_path, map_location=args.device)
    model.load_state_dict(checkpoint['model_state_dict'])

    sig = torch.nn.Sigmoid()

    codebert.to(args.device)
    model.to(args.device)
    codebert.eval()
    model.eval()

    # ------------------------------------------------------------------
    # Prediction Loop
    # ------------------------------------------------------------------
    for rel in test_rel:
        print('Generating prediction of release', rel, 'through', dataset_name)

        # 读取该 release 的所有数据
        test_df = get_df(rel, is_baseline=True) # 假设测试集也在 datasets/preprocessed_data 下，与 my_util 保持一致
        row_list = []

        # 按文件分组处理
        for filename, df in tqdm(test_df.groupby('filename'), desc=f"Predicting {rel}"):
            df = df[df['code_line'].ne('')]

            # 提取元数据
            file_label_series = pd.to_numeric(df['file-label'], errors='coerce').fillna(0).astype(int)
            file_label = bool(file_label_series.iloc[0]) if not file_label_series.empty else False

            line_label_series = pd.to_numeric(df['line-label'], errors='coerce').fillna(0).astype(int)
            line_label = line_label_series.tolist()

            line_number = df['line_number'].tolist()
            code = df['code_line'].tolist()

            # 准备代码 Token (2D List)
            code2d = prepare_code2d(code, to_lowercase=True) # 保持与 train_model 一致的大小写处理

            # 截断处理
            if args.max_train_LOC and len(code2d) > args.max_train_LOC:
                code2d = code2d[:args.max_train_LOC]
                line_label = line_label[:args.max_train_LOC]
                line_number = line_number[:args.max_train_LOC]
                code = code[:args.max_train_LOC]

            # 加载图结构 (Add Self Loop = True)
            edge_index, edge_type = load_graph_for_file(
                dataset_name=dataset_name,
                rel=rel,
                filename=filename,
                num_nodes=len(code2d),
                add_self_loop=True
            )

            # 包装成 List 以适配 TextDataset
            code3d = [code2d]
            edge_index_list = [edge_index]
            edge_type_list = [edge_type]
            line_labels_list = [line_label]
            file_labels_list = [1 if file_label else 0]

            with torch.no_grad():

                dataset_adapter = TextDataset(tokenizer, args, code3d, file_labels_list,
                                              line_labels_list, edge_index_list, edge_type_list)

                # 获取单个样本的数据
                input_ids, f_lab, l_lab, e_idx, e_typ = dataset_adapter[0]

                input_ids = input_ids.to(args.device)       # (num_lines, block_size)
                e_idx = e_idx.to(args.device)
                e_typ = e_typ.to(args.device)

                # 1. CodeBERT 提取每行特征
                attention_mask = input_ids.ne(tokenizer.pad_token_id)
                outputs = codebert(input_ids, attention_mask=attention_mask)
                pooled = outputs.last_hidden_state[:, 0, :]  # (num_lines, embed_dim)

                # 2. LineCodeGSeq 模型预测
                # 模型 forward 需要 List[Tensor] 格式
                cov_inputs = [pooled]
                edge_index_batch = [e_idx]
                edge_type_batch = [e_typ]

                file_logits, line_logits = model(cov_inputs, edge_index_batch, edge_type_batch)

                # 3. 获取结果
                file_prob = sig(file_logits).item() # scalar
                prediction = bool(round(file_prob))

                # 行级结果：移除 padding (虽然这里是一个文件，没有 padding，但保持逻辑一致)
                # line_logits shape: (1, num_lines)
                line_probs_tensor = torch.sigmoid(line_logits[0])
                line_probs = line_probs_tensor.cpu().detach().numpy()

            # 写入 CSV
            for i in range(len(code)):
                cur_line = code[i]
                cur_line_label = line_label[i]
                cur_line_number = line_number[i]
                # 防止索引越界（理应长度一致）
                cur_line_prob = line_probs[i] if i < len(line_probs) else 0.0

                row_dict = {
                    'project': dataset_name,
                    'train': train_rel,
                    'test': rel,
                    'filename': filename,
                    'file-level-ground-truth': file_label,
                    'prediction-prob': file_prob,
                    'prediction-label': prediction,
                    'line-number': cur_line_number,
                    'line-level-ground-truth': bool(cur_line_label),
                    'code-line': cur_line,
                    'line-attention-score': cur_line_prob
                }
                row_list.append(row_dict)

        # 保存结果
        df_result = pd.DataFrame(row_list)
        df_result.to_csv(actual_prediction_dir + train_rel + '-' + rel + '.csv', index=False)
        print('Finished release', rel)


def main():
    all_eval_rels_cross_projects = {
        'activemq': ['camel-2.10.0', 'camel-2.11.0', 'derby-10.5.1.1', 'groovy-1_6_BETA_2', 'hbase-0.95.2',
                     'hive-0.12.0', 'jruby-1.5.0', 'jruby-1.7.0.preview1', 'lucene-3.0.0', 'lucene-3.1', 'wicket-1.5.3'],
        'camel': ['activemq-5.2.0', 'activemq-5.3.0', 'activemq-5.8.0', 'derby-10.5.1.1', 'groovy-1_6_BETA_2',
                  'hbase-0.95.2', 'hive-0.12.0', 'jruby-1.5.0', 'jruby-1.7.0.preview1', 'lucene-3.0.0', 'lucene-3.1',
                  'wicket-1.5.3'],
        'derby': ['activemq-5.2.0', 'activemq-5.3.0', 'activemq-5.8.0', 'camel-2.10.0', 'camel-2.11.0',
                  'groovy-1_6_BETA_2', 'hbase-0.95.2', 'hive-0.12.0', 'jruby-1.5.0', 'jruby-1.7.0.preview1',
                  'lucene-3.0.0', 'lucene-3.1', 'wicket-1.5.3'],
        'groovy': ['activemq-5.2.0', 'activemq-5.3.0', 'activemq-5.8.0', 'camel-2.10.0', 'camel-2.11.0',
                   'derby-10.5.1.1', 'hbase-0.95.2', 'hive-0.12.0', 'jruby-1.5.0', 'jruby-1.7.0.preview1',
                   'lucene-3.0.0', 'lucene-3.1', 'wicket-1.5.3'],
        'hbase': ['activemq-5.2.0', 'activemq-5.3.0', 'activemq-5.8.0', 'camel-2.10.0', 'camel-2.11.0',
                  'derby-10.5.1.1', 'groovy-1_6_BETA_2', 'hive-0.12.0', 'jruby-1.5.0', 'jruby-1.7.0.preview1',
                  'lucene-3.0.0', 'lucene-3.1', 'wicket-1.5.3'],
        'hive': ['activemq-5.2.0', 'activemq-5.3.0', 'activemq-5.8.0', 'camel-2.10.0', 'camel-2.11.0', 'derby-10.5.1.1',
                 'groovy-1_6_BETA_2', 'hbase-0.95.2', 'jruby-1.5.0', 'jruby-1.7.0.preview1', 'lucene-3.0.0',
                 'lucene-3.1', 'wicket-1.5.3'],
        'jruby': ['activemq-5.2.0', 'activemq-5.3.0', 'activemq-5.8.0', 'camel-2.10.0', 'camel-2.11.0',
                  'derby-10.5.1.1', 'groovy-1_6_BETA_2', 'hbase-0.95.2', 'hive-0.12.0', 'lucene-3.0.0', 'lucene-3.1',
                  'wicket-1.5.3'],
        'lucene': ['activemq-5.2.0', 'activemq-5.3.0', 'activemq-5.8.0', 'camel-2.10.0', 'camel-2.11.0',
                   'derby-10.5.1.1', 'groovy-1_6_BETA_2', 'hbase-0.95.2', 'hive-0.12.0', 'jruby-1.5.0',
                   'jruby-1.7.0.preview1', 'wicket-1.5.3'],
        'wicket': ['activemq-5.2.0', 'activemq-5.3.0', 'activemq-5.8.0', 'camel-2.10.0', 'camel-2.11.0',
                   'derby-10.5.1.1', 'groovy-1_6_BETA_2', 'hbase-0.95.2', 'hive-0.12.0', 'jruby-1.5.0',
                   'jruby-1.7.0.preview1', 'lucene-3.0.0', 'lucene-3.1']
    }
    arg = argparse.ArgumentParser()

    arg.add_argument('-file_lvl_gt', type=str, default='datasets/preprocessed_data/',
                     help='The directory of preprocessed data')
    arg.add_argument('-save_model_dir', type=str, default='output/model/LineCodeGSeq/',
                     help='The save directory of model')
    arg.add_argument('-prediction_dir', type=str, default='output/prediction/LineCodeGSeq/cross-release/',
                     help='The results directory of prediction')

    arg.add_argument('-embed_dim', type=int, default=768, help='The input dimension of Bi-GRU')
    arg.add_argument('-gru_hidden_dim', type=int, default=384, help='Hidden size of GRU')
    arg.add_argument('-gru_num_layers', type=int, default=2, help='Number of GRU layers')
    arg.add_argument('-bafn_hidden_dim', type=int, default=512, help='Output dimension of BAFN')
    arg.add_argument('-max_grad_norm', type=int, default=5, help='Max gradient norm')
    arg.add_argument('-use_layer_norm', type=bool, default=True, help='Whether to use layer normalization')
    arg.add_argument('-seed', type=int, default=0, help='Random seed for initialization')
    arg.add_argument('-dropout', type=float, default=0.3, help='Dropout rate')

    # GGNN 相关参数 - 必须与训练时保持一致
    arg.add_argument('-num_relations', type=int, default=3, help='Number of relation types in GGNN (default: 3)')
    arg.add_argument('-ggnn_layers', type=int, default=3, help='Number of GGNN layers')
    arg.add_argument('-max_train_LOC', type=int, default=1200, help='Maximum lines of code per file')

    arg.add_argument('-model_type', type=str, default='roberta', help='The token embedding model')
    arg.add_argument('-model_name_or_path', type=str, default='microsoft/codebert-base',
                     help='The model checkpoint for weights initialization')
    arg.add_argument('-config_name', type=str, default=None,
                     help='Optional pretrained config name or path if not the same as model_name_or_path')
    arg.add_argument('-tokenizer_name', type=str, default='microsoft/codebert-base',
                     help='Optional pretrained tokenizer name or path if not the same as model_name_or_path')
    arg.add_argument('-cache_dir', type=str, default=None,
                     help='Optional directory to store the pre-trained models')
    arg.add_argument('-block_size', type=int, default=75,
                     help='The training dataset will be truncated in blocks of this size for training')
    arg.add_argument('-do_lower_case', action='store_true', help='Set this flag if you are using an uncased model')

    args = arg.parse_args()

    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    set_seed(args.seed)

    if not os.path.exists(args.prediction_dir):
        os.makedirs(args.prediction_dir)

    dataset_names = list(all_eval_rels_cross_projects.keys())
    for dataset_name in dataset_names:
        predict_defective_files_in_releases(args, dataset_name, all_eval_rels_cross_projects)


if __name__ == "__main__":
    main()
