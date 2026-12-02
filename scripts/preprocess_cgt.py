import os
import sys
from pathlib import Path
import subprocess
import shutil
import pandas as pd
import platform

CPU_NAME = platform.node()
if CPU_NAME == 'TxBDC265956':
    CATGT_PATH = r"D:\Git\CatGT-win"
    CATGT_OUT_PATH = r"F:\CATGT"
else: # assume cluster
    assert sys.platform.startswith('linux')
    CATGT_PATH = r"/work/ixb240017/CatGT/CatGT-linux/"
    CATGT_OUT_PATH = r"/scratch/juno/ixb240017/CATGT/"


def catgt_gate(session_path, run_gate, out_root):
    print(run_gate)

    (run_name, gate_num) = run_gate.split('_g')

    if run_name.startswith('SvyPrb'):
        print("Probe survey, skipping")
        return

    out_sess = Path(out_root) / session_path.name / run_gate
    out_path = out_sess / 'raw_ephys_data'
    out_path.mkdir(exist_ok=True, parents=True)

    nidqfiles = [
        nif.name for nif in (session_path / run_gate).glob(f'{run_name}_g{gate_num}_t*.nidq.bin')
    ]
    print(f'\tFound {len(nidqfiles)} triggers')
    # print(nidqfiles)

    trigs = [
        nif.split('_t')[-1].split('.')[0] for nif in nidqfiles
    ]
    # print(trigs)

    if len(trigs) == 0:
        print('No NIDQ files found, skipping')
        return
    
    for rawpath in ['raw_behavior_data', 'raw_video_data']:
        (out_sess / rawpath).mkdir(exist_ok=True, parents=True)

    with open(out_sess / 'process_me.flag', 'w') as _:
        pass

    if sys.platform.startswith('win'):
        runit = 'runit.bat'
    else:
        runit = 'runit.sh'
    
    sub_cmd = [
        runit,
        '-dir='+str(session_path),
        '-dest='+str(out_path),
        f'-run={run_name}',
        f'-g={gate_num}',
        f'-t={trigs[0]},{trigs[-1]}',
        '-ap',
        '-prb=0',
        '-no_tshift', # done in spikeinterface
        '-prb_fld',
        '-out_prb_fld',
        '-no_catgt_fld',
        '-ni',
        '-pass1_force_ni_ob_bin'
    ]
    print(sub_cmd)
    
    cwd = os.getcwd()
    os.chdir(CATGT_PATH)
    subprocess.run(sub_cmd)

    # Copy other metadata files
    for cfg_file in ['nidq.wiring.json', 'config.json']:
        if (session_path / run_gate / cfg_file).exists():
            shutil.copy2(
                session_path / run_gate / cfg_file,
                out_path / cfg_file
            )

    # Concatenate trigger sequence
    seq_files = [
        f'{run_gate}_t{trig}.seq.csv' for trig in trigs
    ]
    seq_offsets = pd.read_csv(
        out_path / f'{run_gate}_ct_offsets.txt',
        delimiter='\t', index_col=0, names=seq_files
    )
    df = []
    for sf in seq_files:
        if (session_path / run_gate / sf).exists():
            dfi = pd.read_csv(session_path / run_gate / sf)
            dfi['smp_nidq'] = seq_offsets.loc['smp_nidq:', sf]
            dfi['sec_nidq'] = seq_offsets.loc['sec_nidq:', sf]
            df.append(dfi)
    if len(df):
        df = pd.concat(df, axis=0, ignore_index=True)
        print(df.head())
        df.to_csv(out_path / f'{run_gate}_tcat.seq.csv', index=False)

    os.chdir(cwd)


def catgt_session(session_path, out_path):
    session_path = Path(session_path)

    run_name = session_path.name
    print(run_name)

    run_gates = [gpath.name for gpath in session_path.glob('*_g*')]
    print(f"Found {len(run_gates)} run_gates:")
    print(run_gates)

    for run_gate in run_gates:
        catgt_gate(session_path, run_gate)


def iter_raw_root():
    pass


if __name__ == '__main__':
    out_root = r"F:\CATGT"
    if len(sys.argv) > 1:
        catgt_session(sys.argv[1])
    else:
        catgt_session(r"C:\Users\ixb240017\Box\TxBDC Physiology Data\LC Pain Project\LC Recordings\20261123_LCP48")
