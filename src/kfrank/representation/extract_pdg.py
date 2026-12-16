import shutil

from tqdm import tqdm

from .data import *
import os
import pandas as pd
import subprocess


_data_root = os.environ.get("KFRANK_DATA_ROOT", "datasets")
save_dir = os.path.join(_data_root, "preprocessed_data") + os.sep
sourcecode_dir = os.path.join(_data_root, "sourcecode") + os.sep
graph_tool_path = os.environ.get(
    "KFRANK_PROPERTY_GRAPH_JAR",
    os.path.join(
        "PropertyGraph-main", "out", "artifacts", "PropertyGraph_jar", "PropertyGraph.jar"
    ),
)
# java -jar PropertyGraph.jar -d test/src -p -c -a


def preprocess_code_line(code_line):
    '''
        input
            code_line (string)
        Replace strings and characters with <str> and <char>.
    '''

    code_line = re.sub("\".*?\"", "<str>", code_line)
    code_line = re.sub("\'.*?\'", "<char>", code_line)

    code_line = code_line.strip()

    return code_line


def get_sourcecode(proj_name):
    """
        input: project
        process: sourcecode
    """
    cur_all_rel = all_releases[proj_name]

    for rel in cur_all_rel:
        df_rel = pd.read_csv(os.path.join(save_dir, f'{rel}.csv'), na_filter=False)

        df_rel['code_line'] = df_rel['code_line'].apply(preprocess_code_line)

        grouped = df_rel.groupby('filename')
        for filename, group in tqdm(grouped, desc=f"{rel} get java files"):
            code = '\n'.join(map(str, group['code_line']))
            output_path = os.path.join(f'{sourcecode_dir}/{proj_name}/{rel}', filename)
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(code)

        print(f'{rel} done')


def get_PDG_dot(proj_name):
    """
        input: project
        get: PDG of each java file
    """

    cur_all_rel = all_releases[proj_name]

    for rel in cur_all_rel:
        df_rel = pd.read_csv(os.path.join(save_dir, f'{rel}.csv'), na_filter=False)
        grouped = df_rel.groupby('filename')
        for filename, group in tqdm(grouped, desc=f"{rel} get pdg files"):

            java_path = f'{sourcecode_dir}/{proj_name}/{rel}/{filename}'
            extract_graph(java_path)


def extract_graph(java_path):
    """Run PropertyGraph for one file and verify the expected DOT output."""
    java_dir = os.path.dirname(java_path)
    name = os.path.splitext(os.path.basename(java_path))[0] + "_pdg.dot"
    pdg_dir = os.path.join(java_dir, "PDG")
    generated = os.path.join(pdg_dir, name)
    if os.path.exists(generated):
        raise FileExistsError(f"Previous extraction output still present: {generated}")
    result = subprocess.run(
        ["java", "-jar", graph_tool_path, "-d", java_path, "-p"],
        capture_output=True, text=True, errors="replace",
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"PropertyGraph failed for {java_path} ({result.returncode}): {detail}")
    if not os.path.isfile(generated):
        raise FileNotFoundError(f"PropertyGraph did not produce {generated}")
    shutil.move(generated, os.path.join(java_dir, name))
    if not os.listdir(pdg_dir):
        os.rmdir(pdg_dir)


if __name__ == '__main__':
    for proj in list(all_releases.keys()):
        get_sourcecode(proj)
        get_PDG_dot(proj)
