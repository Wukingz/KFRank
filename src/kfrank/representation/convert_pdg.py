import time
import numpy as np
import os
import pandas as pd
from tqdm import tqdm
from .data import *


_data_root = os.environ.get("KFRANK_DATA_ROOT", "datasets")
preprocessed_file_path = os.path.join(_data_root, "preprocessed_data") + os.sep
source_code_path = os.path.join(_data_root, "sourcecode") + os.sep


def readData(path, file):
    data = pd.read_csv(path + file, encoding='latin', keep_default_na=False)
    return data


def get_line_num(E):

    result = []
    e = E[E.rfind('<'):E.rfind('>')][1:]
    if '...' in e:
        start_point = int(e[0:e.rfind('...')])
        end_point = int(e[e.rfind('.'):][1:])
        e = list(range(start_point, end_point + 1))
        result = e
    else:
        e = int(e)
        result.append(e)
    return result


def parse_pdg_contents(contents):

    node_lines = {}
    edges = []

    i = 0
    n = len(contents)
    while i < n:
        content = contents[i]

        # ---- 节点解析 ----
        if ('style = ' in content) and ('label = ' in content) \
                and ('fillcolor = aquamarine' not in content) and (' -> ' not in content):

            while ('fillcolor' not in content) or ('shape' not in content) or (not content.endswith('];')):
                i += 1
                if i >= n:
                    break
                content = content + '' + contents[i]
            node = content.split(' ')[0]
            lines = get_line_num(content)
            node_lines[node] = lines

        # ---- 边解析 ----
        if ('->' in content) and ('[style =' in content) and ('label=' in content) and content.endswith('"];'):
            edge_source = content.split(' ')[0]
            edge_target = content.split(' ')[2]
            if 'style = dotted' in content:
                edge_label_flag = 1
                edges.append([edge_source, edge_target, edge_label_flag])
            elif 'style = solid' in content:
                edge_label_flag = 2
                edges.append([edge_source, edge_target, edge_label_flag])

        i += 1

    return node_lines, edges

def parse_pdg_file(dotfile_path):

    try:
        with open(dotfile_path, encoding='utf-8') as f:
            contents = f.read().split('\n')
        node_lines, edges = parse_pdg_contents(contents)
        return node_lines, edges
    except Exception:
        pass

    try:
        with open(dotfile_path, encoding='ansi') as f:
            contents = f.read().split('\n')
        node_lines, edges = parse_pdg_contents(contents)
        return node_lines, edges
    except Exception:
        return {}, []


def get_all_pdg(project, release):

    data_all = readData(path=preprocessed_file_path, file=release + '.csv')
    data = data_all.drop_duplicates('filename', keep='first')

    grouped = data_all.groupby('filename')
    invalid_filenames = []
    for filename, group in grouped:
        java_path = f'{preprocessed_file_path}../sourcecode/{project}/{release}/{filename}'

        real_java_path = f'{source_code_path}{project}/{release}/{filename}'
        pdg_dot_path = real_java_path.replace('.java', '_pdg.dot')
        if not os.path.exists(pdg_dot_path):
            invalid_filenames.append(filename)

    for index in tqdm(data.index, desc=f"{release} files"):
        file_name = str(data.loc[index, 'filename'])
        java_path = str(source_code_path + project + '/' + release + '/' + file_name)
        save_file_name_prefix = java_path.replace('.java', '')

        if ('.java' not in file_name) or (file_name in invalid_filenames):
            continue

        dotfile = str(file_name).replace('.java', '_pdg.dot')
        dotfile_path = f'{source_code_path}{project}/{release}/{dotfile}'

        node_lines, edges = parse_pdg_file(dotfile_path)

        source = []
        target = []
        edge_label = []
        for edge in edges:
            if (edge[0] in node_lines.keys()) and (edge[1] in node_lines.keys()):
                for i in node_lines.get(edge[0]):
                    for j in node_lines.get(edge[1]):
                        source.append(i)
                        target.append(j)
                        edge_label.append(edge[2])

        if len(source) > 0:
            pdg = np.vstack((source, target)).T
            np.savetxt(save_file_name_prefix + '_pdg.txt', pdg, fmt='%d')
            np.savetxt(save_file_name_prefix + '_label.txt', edge_label, fmt='%d')
        else:
            open(save_file_name_prefix + '_pdg.txt', 'w').close()
            open(save_file_name_prefix + '_label.txt', 'w').close()


def main():
    total_time = 0
    count = 0
    for project in all_releases.keys():
        for release in all_releases[project]:
            start_time = time.time()
            get_all_pdg(project=project, release=release)
            end_time = time.time()
            elapsed_time = end_time - start_time
            total_time += elapsed_time
            count += 1
            print(f"Project: {project}, Release: {release}, Time: {elapsed_time} seconds")
    average_time = total_time / count
    print(f"Average Time: {average_time} seconds")


if __name__ == '__main__':
    main()
