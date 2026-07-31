import os, argparse
import random
import numpy as np
import torch
from tqdm import tqdm
from torch.utils.data import Dataset
from transformers import RobertaConfig, RobertaTokenizer, RobertaModel
from .model import LineCodeGSeq
from .data import *
import pandas as pd


class InputFeatures(object):
    def __init__(self, input_ids, file_label, line_labels, edge_index, edge_type):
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

            dataset_ids = [convert_examples_to_features(item, tokenizer, args) for item in dataset]
            self.examples.append(
                InputFeatures(dataset_ids, f_label, l_labels, edge_index, edge_type)
            )

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        feat = self.examples[i]
        return (
            torch.tensor(feat.input_ids, dtype=torch.long),
            float(feat.file_label),
            torch.tensor(feat.line_labels, dtype=torch.float32),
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


def predict_defective_files_in_releases(args, dataset_name):
    actual_save_model_dir = args.save_model_dir + dataset_name + '/'

    train_rel = all_train_releases[dataset_name]
    test_rel = all_eval_releases[dataset_name][1:]

    # Load the pre-trained CodeBERT model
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

    # 使用 LineCodeGSeq 模型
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

    # 加载模型检查点
    checkpoint = torch.load(actual_save_model_dir + 'best_model.pth', map_location=args.device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])

    sig = torch.nn.Sigmoid()

    codebert.to(args.device)
    model.to(args.device)
    codebert.eval()
    model.eval()

    for rel in test_rel:
        print('Generating prediction of release', rel, 'through', dataset_name)

        test_df = get_df(rel)
        row_list = []

        for filename, df in tqdm(test_df.groupby('filename')):
            df = df[df['code_line'].ne('')]

            file_label = bool(df['file-label'].unique())
            line_label = df['line-label'].tolist()
            line_number = df['line_number'].tolist()

            code = df['code_line'].tolist()

            # 准备代码数据
            code2d = prepare_code2d(code, True)

            # 限制最大长度
            if args.max_train_LOC and len(code2d) > args.max_train_LOC:
                code2d = code2d[:args.max_train_LOC]
                line_label = line_label[:args.max_train_LOC]
                line_number = line_number[:args.max_train_LOC]
                code = code[:args.max_train_LOC]

            # 加载图结构
            edge_index, edge_type = load_graph_for_file(
                dataset_name=dataset_name,
                rel=rel,
                filename=filename,
                num_nodes=len(code2d),
                add_self_loop=True
            )

            code3d = [code2d]
            edge_index_list = [edge_index]
            edge_type_list = [edge_type]
            line_labels_list = [line_label]

            with torch.no_grad():
                # 使用 TextDataset 处理数据
                codevec = TextDataset(tokenizer, args, code3d, [file_label], line_labels_list, edge_index_list, edge_type_list)

                input_ids, label, line_labels, edge_index, edge_type = codevec[0]
                input_ids = input_ids.to(args.device)

                # 获取 CodeBERT 嵌入
                attention_mask = input_ids.ne(tokenizer.pad_token_id)
                outputs = codebert(input_ids, attention_mask=attention_mask)
                pooled = outputs.last_hidden_state[:, 0, :]  # (L, embed_dim)

                # 模型预测
                file_logits, line_logits = model([pooled], [edge_index], [edge_type])
                file_prob = sig(file_logits).item()
                prediction = bool(round(file_prob))

                # 获取行级预测分数
                line_probs = torch.sigmoid(line_logits[0]).cpu().detach().numpy()

            torch.cuda.empty_cache()

            for i in range(0, len(code)):
                cur_line = code[i]
                cur_line_label = line_label[i]
                cur_line_number = line_number[i]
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
                    'line-level-ground-truth': cur_line_label,
                    'code-line': cur_line,
                    'line-attention-score': cur_line_prob
                }
                row_list.append(row_dict)

        df = pd.DataFrame(row_list)
        df.to_csv(args.prediction_dir + rel + '.csv', index=False)
        print('Finished release', rel)


def main():
    arg = argparse.ArgumentParser()

    arg.add_argument('-file_lvl_gt', type=str, default='datasets/preprocessed_data/',
                     help='The directory of preprocessed data')
    arg.add_argument('-save_model_dir', type=str, default='output/model/LineCodeGSeq/',
                     help='The save directory of model')
    arg.add_argument('-prediction_dir', type=str, default='output/prediction/LineCodeGSeq/within-release/',
                     help='The results directory of prediction')

    arg.add_argument('-embed_dim', type=int, default=768, help='The input dimension of Bi-GRU')
    arg.add_argument('-gru_hidden_dim', type=int, default=384, help='Hidden size of GRU')
    arg.add_argument('-gru_num_layers', type=int, default=2, help='Number of GRU layers')
    arg.add_argument('-bafn_hidden_dim', type=int, default=512, help='Output dimension of BAFN')
    arg.add_argument('-max_grad_norm', type=int, default=5, help='Max gradient norm')
    arg.add_argument('-use_layer_norm', type=bool, default=True, help='Whether to use layer normalization')
    arg.add_argument('-seed', type=int, default=0, help='Random seed for initialization')
    arg.add_argument('-dropout', type=float, default=0.3, help='Dropout rate')

    # GGNN 相关参数
    arg.add_argument('-num_relations', type=int, default=3, help='Number of relation types in GGNN')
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

    dataset_names = list(all_releases.keys())
    for dataset_name in dataset_names:
        predict_defective_files_in_releases(args, dataset_name)


if __name__ == "__main__":
    main()
