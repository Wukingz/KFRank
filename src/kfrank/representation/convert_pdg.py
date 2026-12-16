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
    data = pd.read_csv(path + file, encoding='utf-8-sig', keep_default_na=False)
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
        with open(dotfile_path, encoding="utf-8-sig") as f:
            contents = f.read().splitlines()
    except UnicodeDecodeError:
        with open(dotfile_path, encoding="mbcs" if os.name == "nt" else "latin-1") as f:
            contents = f.read().splitlines()
    if not any("digraph" in line for line in contents):
        raise ValueError(f"Expected a directed DOT graph in {dotfile_path}")
    nodes, edges = parse_pdg_contents(contents)
    if not edges and any(" -> " in line and ("[style = dotted" in line or "[style = solid" in line)
                         for line in contents):
        raise ValueError(f"No recognized directed relations in {dotfile_path}")
    return nodes, edges


def get_all_pdg(project, release):
    data = readData(path=preprocessed_file_path, file=release + '.csv')
    names = [name for name in data['filename'].unique() if name.endswith('.java')]
    with_edges = 0
    for file_name in tqdm(names, desc=f"{release} files"):
        java_path = os.path.join(source_code_path, project, release, file_name)
        save_file_name_prefix = os.path.splitext(java_path)[0]
        dotfile_path = save_file_name_prefix + '_pdg.dot'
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

        if edges and not node_lines:
            raise ValueError(f"No line mappings in {dotfile_path}")
        if len(source) > 0:
            with_edges += 1
            pdg = np.vstack((source, target)).T
            np.savetxt(save_file_name_prefix + '_pdg.txt', pdg, fmt='%d')
            np.savetxt(save_file_name_prefix + '_label.txt', edge_label, fmt='%d')
        else:
            open(save_file_name_prefix + '_pdg.txt', 'w').close()
            open(save_file_name_prefix + '_label.txt', 'w').close()

    print(f"{release}: {len(names)} graphs converted, {with_edges} with line edges, "
          f"{len(names) - with_edges} without line edges.")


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
