#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Developed by Guido Meijer (www.guidomeijer.com)

"""
# flake8: noqa E501

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from os.path import join, isfile, isdir
import gc
from pathlib import Path, WindowsPath, PosixPath
import shutil
from glob import glob
import json
from scipy.signal import welch, find_peaks, sosfiltfilt, butter
import spikeinterface.full as si
import spikeinterface.curation as sc
from spikeinterface.core.template_tools import get_template_extremum_channel
import mtscomp
from brainbox.metrics.single_units import spike_sorting_metrics
from brainbox.metrics.single_units import METRICS_PARAMS as ibl_qc_default_params
from ibllib.ephys.spikes import sync_spike_sorting
from ibllib.pipes.ephys_tasks import EphysSyncPulses, EphysSyncRegisterRaw, EphysPulses
import spikeglx
from phylib.io.model import load_model, TemplateModel
from phylib.io.alf import EphysAlfCreator
from .utils import load_neural_data, dump_json, load_json, threshold_vns_current

DEFAULT_SETTINGS = load_json(Path(__file__).parent.parent.parent / 'config' / 'settings.json')


class Pipeline:

    def __init__(self, settings_file, data_path=None):

        settings_file = Path(settings_file)
        if data_path:
            data_path = Path(data_path)

        project_root = Path(__file__).parent.parent.parent
        config_dir = project_root / 'config'
        bombcell_file = config_dir / 'si_bombcell_params.json'
        lc_bombcell_file = config_dir / 'si_bombcell_params_lc.json'
        ibl_qc_file = config_dir / 'ibl_qc_params.json'
        unitrefine_file = config_dir / 'unitrefine_params.json'
        self.settings = DEFAULT_SETTINGS

        # Check if the config file exists
        if not settings_file.is_file():
            raise FileNotFoundError(
                f'Configuration file not found at {settings_file}\n'
                'Please run "powerpixels-setup" to create the default files.'
            )

        # Load in config files
        with open(settings_file, 'r') as openfile:
            cfg = json.load(openfile)
        cfg['DATA_FOLDER'] = Path(data_path)
        self.settings.update(cfg)
        self.nidq_sync = dict()
        self.sync_map = dict()
        if self.settings['USE_NIDAQ']:
            self.nidq_sync = load_json(config_dir / 'wiring' / 'nidq.wiring.json')
        self.probe_sync = load_json(config_dir / 'wiring' / '3B.wiring.json')
        with open(bombcell_file, 'r') as openfile:
            self.bombcell_params = json.load(openfile)
        with open(lc_bombcell_file, 'r') as openfile:
            self.bombcell_params_lc = json.load(openfile)
        with open(ibl_qc_file, 'r') as openfile:
            self.ibl_qc_params = json.load(openfile)
        with open(unitrefine_file, 'r') as openfile:
            self.unitrefine_params = json.load(openfile)

        self.session_path = Path(self.settings['DATA_FOLDER'])
        self.alf_path = self.session_path / f"alf-{self.settings['IDENTIFIER']}"
        os.makedirs(self.alf_path, exist_ok=True)

        # Check spike sorter
        if self.settings['SPIKE_SORTER'][:8] != 'kilosort':
            print('\n --- WARNING: use Kilosort (any version) for full functionality of the pipeline --- \n')

        # Set si job kwargs
        job_kwargs = si.get_best_job_kwargs()
        si.set_global_job_kwargs(**job_kwargs)

        # Load in spike sorting parameters
        if (config_dir / 'sorter_params' / f'{self.settings["SPIKE_SORTER"]}_params.json').is_file():
            with open(config_dir / 'sorter_params'
                      / f'{self.settings["SPIKE_SORTER"]}_params.json', 'r') as openfile:
                self.sorter_params = json.load(openfile)
        else:
            print('Did not find spike sorter parameter file, loading defaults..')
            self.sorter_params = si.get_default_sorter_params(self.settings['SPIKE_SORTER'])

        self.validate_settings()


    def validate_settings(self):
        if self.settings['SINGLE_SHANK'] not in ['car_local', 'car_global', 'destripe']:
            raise ValueError('SINGLE_SHANK should be set to "car_global", "car_local" or "destripe"')
        if self.settings['MULTI_SHANK'] not in ['car_local', 'car_global', 'destripe']:
            raise ValueError('MULTI_SHANK should be set to "car_global", "car_local" or "destripe"')

        for force_param in ['FORCE_NIDAQ', 'FORCE_SORT', 'FORCE_QC', 'FORCE_CURATE']:
            if force_param not in self.settings:
                self.settings[force_param] = False
        
    def settings_dict(self):
        sd = {}
        for k, v in self.settings.items():
            if isinstance(v, WindowsPath) or isinstance(v, PosixPath):
                sd[k] = str(v)
            else:
                sd[k] = v
        return sd


    def detect_data_format(self):
    
        if len(list((self.session_path / 'raw_ephys_data').rglob('continuous.dat'))) > 0:
            self.data_format = 'openephys'
            print('OpenEphys recording detected')
        elif len(list((self.session_path / 'raw_ephys_data').rglob('*ap.meta'))) > 0:
            self.data_format = 'spikeglx'
            print('SpikeGLX recording detected')
        else:
            print(f'Could not detect recording in {self.session_path / "raw_ephys_data"}')
            return


    def restructure_files(self):
        """
        Restructure the raw data files with improved robustness.
        """
        raise NotImplementedError("Restructuring requested.")

        # Detect data format if necessary
        if not hasattr(self, 'data_format'):
            self.detect_data_format()

        if self.data_format != 'spikeglx':
            return

        raw_dir = self.session_path / 'raw_ephys_data'

        # Early exit if probes are already structured
        if list(raw_dir.rglob('probe*')):
            return

        # Get only directory children
        dirs = [x for x in raw_dir.iterdir() if x.is_dir()]
        if not dirs:
            return

        # Case 1: SpikeGLX default nested structure (session/g0/...)
        # Check if the folder has a _g but no imec
        if (len(dirs) == 1) and (('_g' in dirs[0].name) and ('imec' not in dirs[0].name)):
            g_dir = dirs[0]
            for item in g_dir.iterdir():
                dest = raw_dir / item.name
                if not dest.exists():
                    shutil.move(str(item), str(dest))

            # Cleanup empty g-folder
            if not any(g_dir.iterdir()):
                g_dir.rmdir()

            # Refresh dir list for the imec renaming step
            dirs = [x for x in raw_dir.iterdir() if x.is_dir()]

        # Case 2: Multi-run check
        if (len([d for d in dirs if '_g' in d.name]) > 1) and ('imec' not in dirs[0].name):
            print(f"ERROR: Multiple runs detected in {raw_dir}. Manual intervention required.")
            return

        # Case 3: Standardize imec folder names to probeXX
        for imec_dir in raw_dir.glob('*imec*'):
            # Extract the number after 'imec' properly
            # e.g., 'my_run_g0_imec0' -> '0'
            try:
                probe_idx = imec_dir.name.split('imec')[-1]
                new_name = raw_dir / f"probe{probe_idx.zfill(2)}"  # e.g., probe00

                if imec_dir == new_name:
                    continue

                if not new_name.exists():
                    imec_dir.rename(new_name)
                else:
                    print(f"WARNING: Cannot rename {imec_dir.name}, {new_name.name} already exists.")
            except (IndexError, ValueError):
                print(f"WARNING: Could not parse probe index from {imec_dir.name}")

    
    def set_nidq_paths(self):
        """
        Create paths for the BNC breakout box of the NIDAQ

        """


        # Detect data format if necessary
        if not hasattr(self, 'data_format'):
            self.detect_data_format()

        if self.data_format == 'spikeglx':
            # Set path to nidq file
            if len(list((self.session_path / 'raw_ephys_data').glob('*.nidq.*bin'))) > 0:
                self.nidq_file = list((self.session_path / 'raw_ephys_data').glob('*.nidq.*bin'))[0]        
            else:
                print("No nidq.*bin file found.")
                self.settings['USE_NIDAQ'] = False
                self.settings['FORCE_NIDAQ'] = False
                return

        if self.settings['USE_NIDAQ']:
            if (self.nidq_file.parent / 'nidq.wiring.json').exists():
                self.nidq_sync = load_json(self.nidq_file.parent / 'nidq.wiring.json')
                # self.nidq_sync = load_json(self.nidq_file.with_suffix('.wiring.json')) # TODO: make this the file name
            if (self.session_path / 'raw_ephys_data' / '_spikeglx_sync.pinout.json').exists():
                self.sync_map = load_json(self.session_path / 'raw_ephys_data' / '_spikeglx_sync.pinout.json')
        
        #HACK for some reason AI2 reads as #XA1 in read_spi
        if 'SYNC_WIRING_ANALOG' in self.nidq_sync:
            self.nidq_sync['SYNC_WIRING_ANALOG']['AI1'] = "vns_voltage"
            del self.nidq_sync['SYNC_WIRING_ANALOG']['AI2']



    def extract_sync_pulses(self):
        """
        Extract the synchronization pulses coming into the BNC breakout box of the NIDAQ
        This also prepares for the synchronization of the spike times to the NIDAQ clock later on

        """

        # Extract sync pulses from spikeGLX recordings
        if self.data_format == 'spikeglx':
            
            if not (self.session_path / 'raw_ephys_data' / '_spikeglx_sync.times.npy').exists() or self.settings['FORCE_NIDAQ']:
                
                # Create synchronization file
                dump_json(self.nidq_sync, self.nidq_file.with_suffix('.wiring.json'))

                # Create nidq sync file
                task = EphysSyncRegisterRaw(session_path=self.session_path,
                                            sync_collection='raw_ephys_data',
                                            location='local')
                task.run()
                
                self.nidq_file = self.nidq_file.with_suffix('.cbin')

                # Extract sync pulses
                task = EphysSyncPulses(session_path=self.session_path, sync='nidq',
                                    sync_ext='bin', sync_namespace='spikeglx',
                                    sync_collection='raw_ephys_data',
                                    device_collection='raw_ephys_data')
                task.run(overwrite=self.settings['FORCE_NIDAQ'])

            # Decompress nidq cbin again
            if self.nidq_file.suffix == '.cbin':
                ch_path = list((self.session_path / 'raw_ephys_data').glob('*ch'))[0]
                r = mtscomp.Reader(chunk_duration=1.)
                r.open(self.nidq_file.with_suffix('.cbin'), ch_path)
                r.tofile(self.nidq_file.with_suffix('.bin'))
                r.close()
                os.remove(self.nidq_file.with_suffix('.cbin'))
                self.nidq_file = self.nidq_file.with_suffix('.bin')

            if not (self.session_path / 'analog.timestamps.npy').exists() or self.settings['FORCE_NIDAQ']:
                # Extract analog sync data
                nidq_data = si.read_spikeglx(self.session_path, stream_id='nidq')
                for ii, ch_name in enumerate(self.nidq_sync['SYNC_WIRING_ANALOG'].keys()):
                    analog_trace = np.squeeze(nidq_data.get_traces(channel_ids=[f'nidq#XA{ch_name[-1]}']))
                    timestamps = nidq_data.get_times()
                    np.save(self.session_path / ('raw_ephys_data/analog.' + self.nidq_sync['SYNC_WIRING_ANALOG'][ch_name] + '.npy'),
                            analog_trace)
                    if ii == 0:
                        np.save(self.session_path / 'raw_ephys_data/analog.timestamps.npy', timestamps)

            if not (self.session_path / 'raw_ephys_data/_spikeglx_sync.times.npy').exists() or self.settings['FORCE_NIDAQ']:
                # Extract digital sync timestamps
                self.sync_map = spikeglx.get_sync_map(self.nidq_file.with_suffix('.wiring.json'))
                dump_json(self.sync_map, join(self.session_path, 'raw_ephys_data', '_spikeglx_sync.pinout.json'))

                sync_times = np.load(join(self.session_path, 'raw_ephys_data', '_spikeglx_sync.times.npy'))
                sync_polarities = np.load(join(self.session_path, 'raw_ephys_data', '_spikeglx_sync.polarities.npy'))
                sync_channels = np.load(join(self.session_path, 'raw_ephys_data', '_spikeglx_sync.channels.npy'))
                for ch_name, pin in self.sync_map.items():
                    if ch_name == 'imec_sync':
                        continue
                    nidq_pulses = sync_times[(sync_channels == pin) & (sync_polarities == 1)]
                    np.save(join(self.alf_path, ch_name + '_onset.times.npy'),
                            nidq_pulses)
                    nidq_pulses = sync_times[(sync_channels == pin) & (sync_polarities == -1)]
                    np.save(join(self.alf_path, ch_name + '_offset.times.npy'),
                            nidq_pulses)

        else:
            # elif self.data_format == 'openephys':
            # TO DO
            print('TO DO')
            raise NotImplementedError("NIDAQ support for SpikeGLX recordings only")
        
        return True

    def extract_stim_pulses(self):
        if 'vns_current' not in self.sync_map:
            print("No VNS current AI channel specified in " + str(self.nidq_file))
            print(self.sync_map)
            return True
        
        if (self.alf_path / 'vns_train_onset.times.npy').exists() and (not self.settings['FORCE_NIDAQ']):
            return True

        sync_times = np.load(join(self.session_path, 'raw_ephys_data', '_spikeglx_sync.times.npy'))
        sync_channels = np.load(join(self.session_path, 'raw_ephys_data', '_spikeglx_sync.channels.npy'))
        sync_polarities = np.load(join(self.session_path, 'raw_ephys_data', '_spikeglx_sync.polarities.npy'))

        # Get VNS train digital pin
        train_do = self.sync_map['vns_train']
        train_onsets = sync_times[(sync_channels == train_do) & (sync_polarities == 1)]
        train_offsets = sync_times[(sync_channels == train_do) & (sync_polarities == -1)]

        # Remove pre onset offsets and post offset onsets
        if len(train_onsets) > 0 or len(train_offsets) > 0:
            train_onsets = train_onsets[train_onsets < train_offsets[-1]]
            train_offsets = train_offsets[train_offsets > train_onsets[0]]
        # Make on and off same length, convert to samples
        sr = spikeglx.Reader(self.nidq_file)
        train_onoff = (np.array(list(zip(train_onsets - 0.05, train_offsets + 0.05))) * sr.fs).astype(int)
        true_train_onoff = np.copy(train_onoff).reshape((-1,2))

        # Get the VNS blanking period from ms to samples
        blank_start, blank_stop = [int(t * sr.fs / 1000) for t in self.settings['VNS_BLANK']]
        # Get the VNS analog indices from combined indices
        current_idx = 0 # TODO: Remove hardcode
        voltage_idx = -1
        if 'vns_voltage' in self.sync_map:
            voltage_idx = 1

        vns_times, vns_train, vns_current, vns_voltage = [], [], [], []
        for tr_i, (tr_on, tr_off) in enumerate(train_onoff):
            analog_tr = sr.read_sync_analog(slice(tr_on, tr_off))
            current_thresh = threshold_vns_current(analog_tr[:, current_idx])
            # plt.plot(current_thresh), plt.title('current thresh'), plt.show()
            pulse_onset = np.where(np.diff(current_thresh) == 1)[0]
            vns_times.append((pulse_onset + tr_on) / sr.fs)
            vns_train.append(np.full_like(pulse_onset, fill_value=tr_i))
            
            if len(pulse_onset):
                true_train_onoff[tr_i,:] = [
                    np.min(pulse_onset) + blank_start + tr_on,
                    np.max(pulse_onset) + blank_stop + tr_on
                ]

            for p_i, p_on in enumerate(pulse_onset):
                vns_tmp = np.zeros((blank_stop - blank_start,))
                vns_tmp[:] = analog_tr[blank_start + p_on:blank_stop + p_on, current_idx]
                vns_current.append(vns_tmp)
                if voltage_idx > -1:
                    vns_tmp = np.zeros((blank_stop - blank_start,))
                    vns_tmp[:] = analog_tr[blank_start + p_on:blank_stop + p_on, voltage_idx]
                    vns_voltage.append(vns_tmp)

        if len(vns_times):
            vns_times = np.hstack(vns_times)
        if len(vns_train):
            vns_train = np.hstack(vns_train)
        if len(vns_current):
            vns_current = np.vstack(vns_current)
            vns_current_amps = np.max(np.abs(vns_current), axis=-1)
        else:
            vns_current_amps = []
        if len(vns_voltage):
            vns_voltage = np.vstack(vns_voltage)
            vns_voltage_amps = np.max(np.abs(vns_voltage), axis=-1)
        else:
            vns_voltage_amps = []

        true_train_onoff = true_train_onoff / sr.fs
        
        np.save(join(self.alf_path, 'vns_train_onset.times.npy'), true_train_onoff[:,0])
        np.save(join(self.alf_path, 'vns_train_offset.times.npy'), true_train_onoff[:,1])
        np.save(join(self.alf_path, 'vns_pulse.times.npy'), vns_times)
        np.save(join(self.alf_path, 'vns_pulse.train.npy'), vns_train)
        np.save(join(self.alf_path, 'vns_current.waveforms.npy'), vns_current)
        np.save(join(self.alf_path, 'vns_current.amps.npy'), vns_current_amps)
        np.save(join(self.alf_path, 'vns_voltage.waveforms.npy'), vns_voltage)
        np.save(join(self.alf_path, 'vns_voltage.amps.npy'), vns_voltage_amps)

        if len(vns_current):
            fig, axs = plt.subplots(5, (len(train_onoff) // 5) + 1, sharex=True, sharey=True, figsize=(12,12))
            for tr_i, ax in enumerate(axs.flat):
                if np.sum(vns_train==tr_i) == 0:
                    continue
                ax.plot(np.arange(blank_start, blank_stop) / sr.fs, vns_current[vns_train==tr_i].T)
                amp = np.mean(np.max(vns_current[vns_train==tr_i], axis=1))
                ax.set_title(f"{amp:0.2f} mA")
            fig.suptitle("VNS Current Waveforms")
            plt.tight_layout()
            fig.savefig(join(self.alf_path, 'vns_pulse.current.png'))

        if len(vns_voltage):
            fig, axs = plt.subplots(5, (len(train_onoff) // 5) + 1, sharex=True, sharey=True, figsize=(12,12))
            for tr_i, ax in enumerate(axs.flat):
                if np.sum(vns_train==tr_i) == 0:
                    continue
                ax.plot(np.arange(blank_start, blank_stop) / sr.fs, vns_voltage[vns_train==tr_i].T)
                amp = np.mean(np.max(vns_voltage[vns_train==tr_i], axis=1))
                ax.set_title(f"{amp:0.2f} V")
            fig.suptitle("VNS Voltage Waveforms")
            plt.tight_layout()
            fig.savefig(join(self.alf_path, 'vns_pulse.voltage.png'))
        
        # plt.show()
        plt.close('all')
        return True


    def set_probe_paths(self, probe):

        # Detect data format if necessary
        if not hasattr(self, 'data_format'):
            self.detect_data_format()

        # Set the current probe and results directory
        self.this_probe = probe
        self.results_path = self.alf_path / self.this_probe
        self.sorter_path = self.results_path / self.settings['SPIKE_SORTER']
        os.makedirs(self.sorter_path, exist_ok=True)

        # Set SpikeGLX specific paths
        if self.data_format == 'spikeglx':
            self.probe_path = self.session_path / 'raw_ephys_data' / probe
            self.ap_file = list(self.probe_path.glob('*ap.*bin'))[0]
            if len(list((self.session_path / 'raw_ephys_data' / probe).glob('*ap.meta'))) == 1:
                self.meta_file = list(self.probe_path.glob('*ap.meta'))[0]
            if os.path.exists(self.ap_file.with_suffix('.wiring.json')):
                self.probe_sync = load_json(self.ap_file.with_suffix('.wiring.json'))

        # Set OpenEphys specific paths
        elif self.data_format == 'openephys':
            for ap_path in (self.session_path / 'raw_ephys_data').rglob('continuous*'):
                if (
                    (ap_path.parent.parts[-1].split('.')[-1] == f'{self.this_probe}-AP')
                    or (ap_path.parent.parts[-1].split('.')[-1] == f'{self.this_probe}')
                ):
                    self.ap_file = ap_path
            self.meta_file = list((self.session_path / 'raw_ephys_data').rglob('structure.oebin'))[0]

        return


    def decompress(self):
        """
        Decompress data before running the pipeline, some elements like Bombcell need to have
        uncompressed raw data as input

        """
        raise NotImplementedError("No decompression allowed")

        # If data is not compressed stop this process
        if (self.ap_file.suffix == '.bin') or (self.ap_file.suffix == '.dat'):
            return True

        if self.ap_file.suffix == '.cbin':

            # Recording is compressed by a previous run, decompress it before spike sorting
            ch_path = list(self.probe_path.glob('*ch'))[0]
            r = mtscomp.Reader(chunk_duration=1.)
            r.open(self.ap_file, ch_path)
            r.tofile(self.ap_file.parent / (self.ap_file.stem + '.bin'))
            r.close()

            # # Remove compressed bin file after decompression
            # if self.ap_file.is_file() and Path(self.ap_file.stem + '.bin').is_file():
            #     os.remove(self.ap_file)
            self.ap_file = self.ap_file.parent / (self.ap_file.stem + '.bin')

        elif self.ap_file.suffix == '.zarr':

            # Decompress zarr file
            comp_rec = si.load(self.ap_file)
            si.write_binary_recording(
                comp_rec, file_paths=[self.ap_file.parent / (self.ap_file.stem + '.dat')])

            # Remove compressed bin file after decompression
            if self.ap_file.is_dir() and Path(self.ap_file.stem + '.dat').is_file():
                shutil.rmtree(self.ap_file)
            self.ap_file = self.ap_file.parent / (self.ap_file.stem + '.dat')

        return True

    def load_raw_binary(self):

        # Detect data format if necessary
        if not hasattr(self, 'data_format'):
            self.detect_data_format()

        # Load in raw data
        if self.data_format == 'spikeglx':
            if len(glob(join(self.probe_path, '*ap.cbin'))) > 0:
                rec = si.read_cbin_ibl(self.probe_path)
            else:
                rec = si.read_spikeglx(
                    self.probe_path,
                    stream_id=si.get_neo_streams('spikeglx', self.probe_path)[0][0])

        elif self.data_format == 'openephys':
            stream_names, _ = si.read_openephys(
                self.session_path, stream_id='0').get_streams(self.session_path)
            these_streams = [i for i in stream_names if self.this_probe in i]
            if len(these_streams) == 1:  # NP2 recording
                rec_stream = these_streams[0]
            elif len(these_streams) == 2:  # NP1 recording
                rec_stream = [i for i in stream_names if self.this_probe + '-AP' in i][0]
            rec = si.read_openephys(self.session_path, stream_name=rec_stream)

        return rec
    
    def remove_artifacts(self, rec):
        ch_ex = rec.channel_ids[:1]
        rec_rm = rec
        rec_start = rec_rm.get_start_time(segment_index=0)
        if 'VNS_BLANK' in self.settings:
            print('Removing stimulation artifact.. ')
            stim_times = np.load(self.alf_path / 'vns_pulse.times.npy')
            stim_times_list = []
            for segi in range(rec_rm.get_num_segments()):
                start = rec_rm.get_start_time(segment_index=segi) - rec_start
                end = rec_rm.get_end_time(segment_index=segi) - rec_start
                stim_times_list.append(
                    (stim_times[np.logical_and(stim_times >= start, stim_times <= end)] * rec_rm.sampling_frequency).astype(int)
                )
            rec_rm = si.remove_artifacts(
                rec_rm,
                stim_times_list,
                ms_before=abs(self.settings['VNS_BLANK'][0]),
                ms_after=abs(self.settings['VNS_BLANK'][1]),
                mode='linear'
            )
            fig, axs = plt.subplots(1,2)
            for seg, stim_times in enumerate(stim_times_list):
                for stim_time in stim_times:
                    sli = (
                        stim_time - int(np.abs(self.settings['VNS_BLANK'][0] / 1000 * rec_rm.sampling_frequency))-5,
                        stim_time + int(np.abs(self.settings['VNS_BLANK'][1] / 1000 * rec_rm.sampling_frequency))+5
                    )
                    tr = rec.get_traces(segment_index=seg, start_frame=sli[0], end_frame=sli[-1], channel_ids=ch_ex)
                    axs.flat[0].plot(np.arange(sli[0]-stim_time, sli[1]-stim_time) / rec_rm.sampling_frequency, tr)
                    tr = rec_rm.get_traces(segment_index=seg, start_frame=sli[0], end_frame=sli[-1], channel_ids=ch_ex)
                    axs.flat[1].plot(np.arange(sli[0]-stim_time, sli[1]-stim_time) / rec_rm.sampling_frequency, tr)
            fig.savefig(self.results_path / 'vns_removed')
        if 'TAP_BLANK' in self.settings:
            stim_times = []
            for ch_name in ['tail_tap', 'jaw_tap', 'paw_tap']:
                print(f'Removing {ch_name} artifact.. ')
                for edge in ['onset', 'offset']:
                    tap_file = f'{ch_name}_{edge}.times.npy'
                    stim_times.append(np.load(self.alf_path / tap_file))
            stim_times = np.hstack(stim_times)

            stim_times_list = []
            for segi in range(rec_rm.get_num_segments()):
                start = rec_rm.get_start_time(segment_index=segi) - rec_start
                end = rec_rm.get_end_time(segment_index=segi) - rec_start
                stim_times_list.append(
                    (stim_times[np.logical_and(stim_times >= start, stim_times <= end)] * rec_rm.sampling_frequency).astype(int)
                )
            rec_rm = si.remove_artifacts(
                rec_rm,
                stim_times_list,
                ms_before=abs(self.settings['TAP_BLANK'][0]),
                ms_after=abs(self.settings['TAP_BLANK'][1]),
                mode='linear'
            )
            fig, axs = plt.subplots(1,2)
            for seg, stim_times in enumerate(stim_times_list):
                for stim_time in stim_times:
                    sli = (
                        stim_time - int(np.abs(self.settings['TAP_BLANK'][0] / 1000 * rec_rm.sampling_frequency)) - 5,
                        stim_time + int(np.abs(self.settings['TAP_BLANK'][1] / 1000 * rec_rm.sampling_frequency)) + 5
                    )
                    tr = rec.get_traces(segment_index=seg, start_frame=sli[0], end_frame=sli[-1], channel_ids=ch_ex)
                    axs.flat[0].plot(np.arange(sli[0]-stim_time, sli[1]-stim_time) / rec_rm.sampling_frequency, tr)
                    tr = rec_rm.get_traces(segment_index=seg, start_frame=sli[0], end_frame=sli[-1], channel_ids=ch_ex)
                    axs.flat[1].plot(np.arange(sli[0]-stim_time, sli[1]-stim_time) / rec_rm.sampling_frequency, tr)
            fig.savefig(self.results_path / 'tap_removed')
        plt.close('all')
        return rec_rm

    def preprocessing(self, rec: si.BaseRecording):
        """
        Run all the preprocessing steps before spike sorting.

        0. High pass filter
        1. Remove stimulation artifacts
        2. Correct for the inter-sample shift in acquisition 
        3. Detect noisy channels and channels outside of the brain
        4. Remove channels out of the brain and interpolate over noisy channels
        5. - When single shank: perform destriping
           - When 4 shank: do common average referencing
        6. Apply notch filters if requested 

        Returns
        -------
        rec : SpikeInterface recording object
            The final preprocessed recording as a SpikeInterface object.

        """
        
        # Check if preprocessing has already ran
        if (self.session_path / 'raw_ephys_data' / f'{self.this_probe}_preprocessed_temp').is_dir():
            print('\nPreprocessed recording found on disk')
            rec_cached = si.load(
                self.session_path / 'raw_ephys_data' / f'{self.this_probe}_preprocessed_temp')
            return rec_cached
        
        # Load in raw data
        rec = self.load_raw_binary()
                    
        # Apply high-pass filter
        print('Applying high-pass filter.. ')
        rec_filtered = si.highpass_filter(rec, dtype='float32')

        # Correct for inter-sample phase shift
        print('Correcting for phase shift.. ')
        rec_shifted = si.phase_shift(rec_filtered)

        # Remove stimulation artifacts
        rec_rm = rec_shifted
        if self.settings['USE_NIDAQ']:
            rec_rm = self.remove_artifacts(rec_shifted)
        
        # Do common average referencing before detecting bad channels
        rec_comref = si.common_reference(rec_rm)
        
        # Detect dead channels and channels outside of the brain first on the raw data
        print('Detecting and removing dead and out-of-the-brain channels.. ')
        bad_channel_ids, all_channels = si.detect_bad_channels(rec_shifted, seed=42)
        prec_dead_ch = np.sum(all_channels == 'dead') / all_channels.shape[0]
        print(f'{np.sum(all_channels == "dead")} ({prec_dead_ch*100:.0f}%) dead channels')
        dead_channel_ids = rec_comref.get_channel_ids()[all_channels == 'dead']
        prec_out_ch = np.sum(all_channels == 'out') / all_channels.shape[0]
        print(f'{np.sum(all_channels == "out")} ({prec_out_ch*100:.0f}%) channels outside of the brain')
        out_channel_ids = rec_comref.get_channel_ids()[all_channels == 'out']
        
        # Remove dead channels
        rec_no_dead = rec_shifted.remove_channels(remove_channel_ids=np.concatenate((
            out_channel_ids, dead_channel_ids)))
        
        # Now do a common reference and detect noisy channels
        print('Detecting and interpolating over noisy channels.. ')
        rec_comref = si.common_reference(rec_no_dead)
        bad_channel_ids, all_channels = si.detect_bad_channels(rec_no_dead, seed=42)
        prec_noise_ch = np.sum(all_channels == 'noise') / all_channels.shape[0]
        print(f'{np.sum(all_channels == "noise")} ({prec_noise_ch*100:.0f}%) noise channels')
        noisy_channel_ids = rec_no_dead.get_channel_ids()[all_channels == 'noise']
                
        # Interpolate over noisy channels          
        rec_interpolated = si.interpolate_bad_channels(
            rec_shifted, 
            np.concatenate((out_channel_ids, dead_channel_ids, noisy_channel_ids))
        )
        
        # Perform spatial filtering
        if np.unique(rec_interpolated.get_property('group')).shape[0] == 1:
            print(f'Single shank recording detected, performing: {self.settings["SINGLE_SHANK"]}')
            if self.settings['SINGLE_SHANK'] == 'car_global':
                rec_processed = si.common_reference(rec_interpolated)
            elif self.settings['SINGLE_SHANK'] == 'car_local':
                rec_processed = si.common_reference(rec_interpolated, reference='local',
                                                    local_radius=self.settings['LOCAL_RADIUS'])
            elif self.settings['SINGLE_SHANK'] == 'destripe':
                rec_processed = si.highpass_spatial_filter(rec_interpolated)
        else:
            print(f'Multi shank recording detected, performing: {self.settings["MULTI_SHANK"]}')
            if self.settings['MULTI_SHANK'] == 'car_global':
                rec_processed = si.common_reference(rec_interpolated)
            elif self.settings['MULTI_SHANK'] == 'car_local':
                try:
                    rec_processed = si.common_reference(rec_interpolated, reference='local',
                                                        local_radius=self.settings['LOCAL_RADIUS'])
                except AssertionError as e:
                    print("Unable to do local reference, defaulting to global")
                    rec_processed = si.common_reference(rec_interpolated)
            elif self.settings['MULTI_SHANK'] == 'destripe':
                print('Performing destriping per shank')
                rec_split = rec_interpolated.split_by(property='group')
                rec_processed_split = si.highpass_spatial_filter(rec_split)
                rec_processed = si.aggregate_channels(rec_processed_split)
        
        # Calculate power spectral density
        data_chunk = si.get_random_data_chunks(rec_processed, num_chunks_per_segment=1,
                                               chunk_size=30000, seed=42)
        all_power = []
        for tr in data_chunk.T:
            f, p = welch(tr, fs=rec_processed.sampling_frequency)
            all_power.append(p)
        mean_power = np.mean(np.vstack(all_power), axis=0)
        
        # Detect peaks
        peak_inds, peak_props = find_peaks(mean_power,
                                           prominence=self.settings['PEAK_THRESHOLD'],)
        peak_freqs = f[peak_inds]
        keep_peaks = peak_freqs > 2000 # only select high frequency peaks
        peak_inds = peak_inds[keep_peaks]
        peak_freqs = peak_freqs[keep_peaks]
        print(f'Detected {peak_inds.shape[0]} peaks in the power spectrum')
        
        # Plot
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.plot(f, mean_power, zorder=0)
        for peak_ind in peak_inds:
            ax.scatter(f[peak_ind], mean_power[peak_ind], marker='x', color='r', zorder=1)
        ax.set(ylabel='Power spectral density', xlabel='Frequency (Hz)')
        plt.tight_layout()
        plt.savefig(self.results_path
                    / f'{self.this_probe} power spectral density.jpg', dpi=600)
        
        # Apply notch filter 
        if peak_freqs.shape[0] > 0:
            rec_notch = rec_processed
            for freq in peak_freqs:
                print(f'Applying notch filter at {int(freq)} Hz..')
                rec_notch = si.notch_filter(rec_notch, freq=freq, q=10)
                
            # Calculate power spectral density
            data_chunk = si.get_random_data_chunks(rec_notch, num_chunks_per_segment=1,
                                                   chunk_size=30000, seed=42)
            all_power = []
            for tr in data_chunk.T:
                f, p = welch(tr, fs=rec_notch.sampling_frequency)
                all_power.append(p)
            mean_power = np.mean(np.vstack(all_power), axis=0)
            
            # Plot power spectrum after notch filters
            fig, ax = plt.subplots(figsize=(10, 7))
            ax.plot(f, mean_power)
            ax.set(ylabel='Power spectral density', xlabel='Frequency (Hz)')
            plt.tight_layout()
            plt.savefig(self.results_path
                        / f'{self.this_probe} power spectral density filtered.jpg', dpi=600)
            
            rec_final = rec_notch
            plt.close('all')
        else:
            rec_final = rec_processed
        
        # Save lazy pipeline to a cached binary on disk        
        rec_cached = rec_final.save(
            folder=self.session_path / 'raw_ephys_data' / f'{self.this_probe}_preprocessed_temp',
            format='binary',
            overwrite=True,
            n_jobs=self.settings['N_CORES']
        )
        
        return rec_cached
    
    
    def spikesorting(self, rec):
        """
        Run spike sorting using SpikeInterface
        
        Returns
        -------
        sort : SpikeInterface object
            The spike sorted output 
            
        """
        
        if (self.sorter_path / 'raw_sorting').exists() and not self.settings['FORCE_SORT']:
            sort = si.read_sorter_folder(self.sorter_path / 'raw_sorting')
            return sort
        
        # Run spike sorting
        try:
            sort = si.run_sorter(
                self.settings['SPIKE_SORTER'],
                rec,
                folder=self.sorter_path / 'raw_sorting',
                remove_existing_folder=True,
                verbose=True,
                docker_image=self.settings['USE_DOCKER'],
                **self.sorter_params)
        except Exception as err:
            
            # Log error to disk
            print(err)
            logf = open(self.session_path / f'{self.this_probe}_error_log.txt', 'w')
            logf.write(str(err))
            logf.close()
            
            # Delete empty sorting directory
            # if self.sorter_path.is_dir():
            #     shutil.rmtree(self.sorter_path)
            
            return None
        
        return sort
        
    
    def neuron_metrics(self, sort, rec):
        """
        Create sorting analyzer for manual curation in SpikeInterface and save to disk

        Parameters
        ----------
        sort : SpikeInterface object
            Result of the spike sorting
        rec : SpikeInterface object
            The preprocessed recording

        """
        
        if os.path.exists(join(self.sorter_path, 'sorting')) and not self.settings['FORCE_QC']:
            return si.load_sorting_analyzer(join(self.sorter_path, 'sorting'))

        # Create a sorting analyzer and save to disk as folder
        sorting_analyzer = si.create_sorting_analyzer(
            sorting=sort,
            recording=rec,
            format='binary_folder',
            folder=join(self.sorter_path, 'sorting'),
            overwrite=self.settings['FORCE_QC']
        )
        
        # Compute a bunch of attributes of the units
        sorting_analyzer.compute([
            'noise_levels',
            'correlograms',
            'isi_histograms',
            'random_spikes',
            'waveforms',
            'templates',
            'template_similarity',
            'principal_components', # HACK slow step
            'unit_locations',
            'spike_locations',
            'spike_amplitudes'
            ]) # amplitude_scalings, template_metrics   
                
        # Compute template metrics
        _ = si.compute_template_metrics(sorting_analyzer, include_multi_channel_metrics=True)
                
        # Compute quality metrics
        _ = sorting_analyzer.compute('quality_metrics', metric_names=si.get_quality_metric_list()) 

        # _ = si.export_report(sorting_analyzer, join(self.sorter_path, 'sorting_report'), remove_if_exists=True, format='pdf')
                                
        return True
    
    def phy_model_from_ks_path(self):
        # https://github.com/int-brain-lab/ibllib/blob/master/ibllib/ephys/ephysqc.py#L455
        NCH_WAVEFORMS=32
        bin_file = self.ap_file
        meta_file = self.ap_file.with_suffix('.meta')
        if meta_file and meta_file.exists():
            meta = spikeglx.read_meta_data(meta_file)
            fs = spikeglx._get_fs_from_meta(meta)
            nch = (spikeglx._get_nchannels_from_meta(meta) -
                len(spikeglx._get_sync_trace_indices_from_meta(meta)))
        else:
            fs = 30000
            nch = 384
        m = TemplateModel(dir_path=self.sorter_path / "raw_sorting" / "sorter_output",
                                dat_path=bin_file,  # this assumes the raw data is in the same folder
                                sample_rate=fs,
                                n_channels_dat=nch,
                                n_closest_channels=NCH_WAVEFORMS)
        m.depths = m.get_depths()
        return m
        

    def export_data(self, rec):
        """
        Calculate raw ephys QC metrics such as AP band RMS and LFP power per channel
        Export spike sorted data in a format the alignment GUI can read in
        
        """
        
        # Load in sorting output
        sorting_analyzer = si.load_sorting_analyzer(self.sorter_path / 'sorting')

        if not (self.sorter_path / 'exported_data').exists() or self.settings['FORCE_QC']:
        #     print("Converting Phy to ALF")
        #     m = self.phy_model_from_ks_path()
        #     _ = EphysAlfCreator(m).convert(
        #         out_path=self.sorter_path,
        #         force=self.settings['FORCE_QC'],
        #     )
        
            # Load in raw LFP
            rec_resampled = si.resample(rec, resample_rate=2500)
            rec_lfp = si.bandpass_filter(rec_resampled, freq_min=1, freq_max=300,
                                        ignore_low_freq_error=True)
            
            # Export data to temporary folder
            si.export_to_ibl_gui(
                sorting_analyzer=sorting_analyzer,
                output_folder=self.sorter_path / 'exported_data',
                lfp_recording=rec_lfp,
                remove_if_exists=True
            )

            # Calculate and save spike samples
            spike_times = np.load(self.sorter_path / 'exported_data' / 'spikes.times.npy')
            spike_samples = np.round(spike_times * rec.get_sampling_frequency()).astype(np.uint64)
            np.save(self.sorter_path / 'exported_data' / 'spikes.samples.npy', spike_samples)
            
            # Copy the extracted data to the parent folder
            # for file_path in (self.sorter_path / 'exported_data').iterdir():
            #     shutil.move(file_path, self.results_path)
            # (self.sorter_path / 'exported_data').rmdir()
        
        # Export to NWB
        if self.settings['NWB_EXPORT']:
            
            print('/nExporting to NWB format/n')
            from neuroconv.datainterfaces import SpikeGLXRecordingInterface
            from neuroconv.datainterfaces import OpenEphysRecordingInterface
            from neuroconv.tools.spikeinterface import write_sorting_analyzer_to_nwbfile
            
            if self.data_format == 'openephys':
                interface = OpenEphysRecordingInterface(folder_path=self.session_path,
                                                        stream_name=rec.stream_name)   
            elif self.data_format == 'spikeglx':
                interface = SpikeGLXRecordingInterface(folder_path=self.session_path,
                                                        stream_name=rec.stream_name)   
            metadata = interface.get_metadata()
            nwbfile = interface.create_nwbfile(metadata=metadata)
            if not (self.sorter_path / 'NWB').is_dir():
                (self.sorter_path / 'NWB').mkdir()            
            write_sorting_analyzer_to_nwbfile(
                sorting_analyzer=sorting_analyzer,
                nwbfile_path=self.sorter_path / 'NWB' / 'sorting_output.nwb',
                nwbfile=nwbfile,
                metadata=metadata,
                overwrite=True,
                recording=rec
            )
        
        return True

    
    def automatic_curation(self):
        """
        Add unit level QC from Kilosort and IBL to the quality metrics so that they show up
        during manual curation

        Parameters
        ----------
        results_path : Path
            Path to where the final results of the spike sorting will be saved.
        sorter_out_path : Path
            Path to the output of Kilosort.

        Returns
        -------
        None.

        """
        if (self.sorter_path / 'clusters.metrics.csv').exists() and not self.settings['FORCE_CURATION']:
            return True
        
        import bombcell as bc
        
        # Get kilosort good indication 
        ks_metric = pd.read_csv(join(self.sorter_path / 'raw_sorting' / 'sorter_output', 'cluster_KSLabel.tsv'),
                                sep='\t')
        
        # Run Bombcell
        print('\nRunning Bombcell..', end=' ')
        if (self.sorter_path / 'bombcell').exists():
            shutil.rmtree(self.sorter_path / 'bombcell')
        if self.settings['SPIKE_SORTER'][-3:] == '2_5':
            kilosort_version = 2
        else:
            kilosort_version = int(self.settings['SPIKE_SORTER'][-1])
        
        """
        param = bc.get_default_parameters(self.sorter_path / 'raw_sorting' / 'sorter_output', 
                                          raw_file=self.ap_file,
                                          meta_file=self.meta_file,
                                          kilosort_version=kilosort_version)
        param['plotGlobal'] = False
        param['verbose'] = False
        param.update(self.bombcell_params)
        try:
            quality_metrics, param, unit_type, unit_type_string = bc.run_bombcell(
                self.sorter_path / 'raw_sorting' / 'sorter_output', self.sorter_path / 'bombcell', param, save_figures=True)
            print('Done')
        except:
            unit_type_string = []
            print('Bombcell failed')
            
        #LC bombcell
        if (self.sorter_path / 'bombcell').exists():
            shutil.rmtree(self.sorter_path / 'bombcell_lc')
        lc_param = bc.get_default_parameters(self.sorter_path / 'raw_sorting' / 'sorter_output', 
                                          raw_file=self.ap_file,
                                          meta_file=self.meta_file,
                                          kilosort_version=kilosort_version)
        lc_param['plotGlobal'] = True
        lc_param['verbose'] = False
        lc_param.update(self.bombcell_params_lc)
        try:
            _, lc_param, lc_unit_type, lc_unit_type_string = bc.run_bombcell(
                self.sorter_path / 'raw_sorting' / 'sorter_output', self.sorter_path / 'bombcell_lc', lc_param, save_figures=True)
            print('Done')
        except Exception as e:
            unit_type_string = []
            print('LC Bombcell failed\n'+e)
        """
       
        # Load in recording
        sorting_analyzer = si.load_sorting_analyzer(self.sorter_path / 'sorting')

        bombcell_labels = sc.bombcell_label_units(
            sorting_analyzer,
            thresholds=self.bombcell_params,
            label_non_somatic=True,
            split_non_somatic_good_mua=True
            # split_non_somatic=True # 0.106.0
        )
        unit_type_string = bombcell_labels['bombcell_label'].to_numpy()
        md = {'noise':0, 'good':1, 'mua':2, 'non_soma_good':3, 'non_soma_mua':4}
        unit_type = np.vectorize(md.get)(unit_type_string)


        bombcell_labels_lc = sc.bombcell_label_units(
            sorting_analyzer,
            thresholds=self.bombcell_params_lc,
            label_non_somatic=True,
            split_non_somatic_good_mua=True
            # split_non_somatic=True # 0.106.0
        )
        bombcell_labels_lc.rename({'bombcell_labels': 'bombcell_labels_lc'}, axis=1, inplace=True)
        lc_unit_type_string = bombcell_labels['bombcell_label'].to_numpy()
        lc_unit_type = np.vectorize(md.get)(lc_unit_type_string)
        
        # Run UnitRefine
        print('\nRunning UnitRefine model..', end=' ')
        
        try:
            # Run UnitRefine
            if self.unitrefine_params['noise_classification']:
                
                # Apply the noise/not-noise model
                noise_neuron_labels = si.auto_label_units(
                    sorting_analyzer=sorting_analyzer,
                    repo_id="SpikeInterface/UnitRefine_noise_neural_classifier_lightweight",
                    trust_model=True,
                )
                
                noise_units = noise_neuron_labels[noise_neuron_labels['prediction']=='noise']
                analyzer_neural = sorting_analyzer.remove_units(noise_units.index)
                
                # Apply the sua/mua model
                sua_mua_labels = si.auto_label_units(
                    sorting_analyzer=analyzer_neural,
                    repo_id=self.unitrefine_params['sua_classifier'],
                    trust_model=True,
                )
                ml_labels = pd.concat([sua_mua_labels, noise_units]).sort_index()
                
            else:
                
                # Only apply the SUA model on all units
                ml_labels = si.auto_label_units(
                    sorting_analyzer = sorting_analyzer,
                    repo_id = self.unitrefine_params['sua_classifier'],
                    trust_model = True
                )
            ml_labels_int = ml_labels['prediction'].map({'noise': 0, 'sua': 1, 'mua': 2}).values
            print('Done')
        except Exception as e:
            print(e)
            print('Unitrefine Failed')
            ml_labels = []
            ml_labels_int = []
                
        # Calculate IBL neuron level QC
        print('\nCalculating IBL neuron-level quality metrics..', end=' ')
        spikes, clusters, channels = load_neural_data(self.sorter_path / 'exported_data')
        ibl_qc_default_params.update(self.ibl_qc_params)
        df_units, rec_qc = spike_sorting_metrics(spikes['times'], spikes['clusters'],
                                                 spikes['amps'], spikes['depths'],
                                                 params=ibl_qc_default_params)
        print('Done')
        
        # Print results
        n_units = len(df_units)
        if len(unit_type_string):
            bc_perc = np.round((np.sum(unit_type_string == "good") / n_units) * 100, 1)
            lc_bc_perc = np.round((np.sum(lc_unit_type_string == "good") / n_units) * 100, 1)
        else:
            unit_type_string = np.full((n_units,), dtype=str, fill_value="FAILED")
            unit_type = np.full((n_units,), dtype=int, fill_value=-1)
            bc_perc = 0
        if len(ml_labels):
            ur_perc = np.round((np.sum(ml_labels['prediction'] == 'sua') / n_units) * 100, 1)
        else:
            ml_labels = {'prediction': ['noise'] * n_units}
            ml_labels_int = np.zeros((n_units,))
            ur_perc = 0
        ibl_perc = np.round((np.sum(df_units['label'] == 1) / n_units) * 100, 1)
        print('\n---------------------------------------------------------\n',
              'Automatic curation results',
              '\n---------------------------------------------------------',
              f'\nLC Bombcell: {np.sum(lc_unit_type_string == "GOOD")} of {n_units} units classified as good ({lc_bc_perc}%)',
              f'\nBombcell: {np.sum(unit_type_string == "GOOD")} of {n_units} units classified as good ({bc_perc}%)',
              f'\nUnitRefine: {np.sum(ml_labels["prediction"] == "sua")} of {n_units} units classified as good ({ur_perc}%)',
              f'\nIBL: {np.sum(df_units["label"] == 1)} of {n_units} units classified as good ({ibl_perc}%)\n')
        
        
        # Add to quality metrics
        qc_metrics = pd.read_csv(join(self.sorter_path, 'sorting', 'extensions', 'quality_metrics',
                                      'metrics.csv'), index_col=0)
        qc_metrics['Kilosort'] = (ks_metric['KSLabel'] == 'good').astype(int)
        qc_metrics.insert(0, 'Kilosort', qc_metrics.pop('Kilosort'))
        qc_metrics['IBL'] = df_units['label']
        qc_metrics.insert(0, 'IBL', qc_metrics.pop('IBL'))
        qc_metrics['UnitRefine'] = ml_labels_int
        qc_metrics.insert(0, 'UnitRefine', qc_metrics.pop('UnitRefine'))
        qc_metrics['Bombcell'] = unit_type.astype(int)
        qc_metrics.insert(0, 'Bombcell', qc_metrics.pop('Bombcell'))
        qc_metrics['LC_Bombcell'] = lc_unit_type.astype(int)
        qc_metrics.insert(0, 'LC_Bombcell', qc_metrics.pop('LC_Bombcell'))
        
        # Save to disk
        qc_metrics.to_csv(join(
            self.sorter_path, 'sorting', 'extensions', 'quality_metrics', 'metrics.csv'))
        np.save(join(self.sorter_path / 'exported_data', 'clusters.iblLabels.npy'), qc_metrics['IBL'])
        np.save(join(self.sorter_path / 'exported_data', 'clusters.kilosortLabels.npy'), qc_metrics['Kilosort'])
        np.save(join(self.sorter_path / 'exported_data', 'clusters.unitrefineLabels.npy'), qc_metrics['UnitRefine'])
        np.save(join(self.sorter_path / 'exported_data', 'clusters.bombcellLabels.npy'), qc_metrics['Bombcell'])
        np.save(join(self.sorter_path / 'exported_data', 'clusters.LCbombcellLabels.npy'), qc_metrics['LC_Bombcell'])
        
        # Copy quality metrics to output folder
        shutil.copy(join(self.sorter_path, 'sorting', 'extensions', 'quality_metrics', 'metrics.csv'),
                    join(self.sorter_path, 'clusters.metrics.csv'))
        
        return True
    
        
    def probe_synchronization(self):
        """
        Extract probe sync signal.

        """
       
        # Create probe wiring file
        dump_json(self.probe_sync, self.ap_file.with_suffix('.wiring.json'))
       
        # Create probe sync file
        task = EphysPulses(session_path=self.session_path, pname=self.this_probe,
                           sync_collection='raw_ephys_data',
                           device_collection='raw_ephys_data',
                           location='local')
        task.run(overwrite=self.settings['FORCE_NIDAQ'])
        
        return True


    def spike_synchronization(self):
        """
        Synchronize spikes of this probe to the NIDAQ base station clock

        """
        sync_spike_sorting(self.ap_file, self.sorter_path / 'exported_data')
        return True
        
    
    def compress_raw_data(self):
        """
        Compress raw data using either zarr or mtscomp compression
        
        """
        print('\nStarting compression of raw data..')
        
        # Load in raw binary
        rec = self.load_raw_binary()
        
        if self.settings['COMPRESSION'] == 'zarr':
            raise NotImplementedError("Zarr compression not implemented")
            
            if self.ap_file.suffix == '.zarr':
                # Recording is already compressed by a previous run
                return True
            
            # Compress raw data to zarr folder
            rec.save(folder=self.ap_file.parent.parent / 'continuous.zarr', format='zarr')
            
            # Move zarr folder to right place
            shutil.move(self.ap_file.parent.parent / 'continuous.zarr',
                        self.ap_file.parent / 'continuous.zarr')
            
            # Delete original .dat file
            del rec
            gc.collect()
            try:
                os.remove(self.ap_file)
            except Exception as err:
                print(err)
                print('\nWARNING: could not delete original raw data file, delete manually!\n')
            
            # Update reference to ap file
            self.ap_file = self.ap_file.parent / (str(self.ap_file.stem) + '.zarr')
            
        elif self.settings['COMPRESSION'] == 'mtscomp':
        
            if self.ap_file.suffix == '.cbin':
                # Recording is already compressed by a previous run
                return True
            
            # Compress
            mtscomp.compress(self.ap_file, str(self.ap_file.with_suffix('.cbin')),
                             str(self.ap_file.with_suffix('.ch')),
                             sample_rate=rec.get_sampling_frequency(),
                             n_channels=rec.get_num_channels() + 1,
                             dtype=rec.get_dtype())
            
            # Delete original bin file
            if self.ap_file.exists():
                os.remove(self.ap_file)
            
            # Update reference to ap file
            self.ap_file = self.ap_file.parent / (str(self.ap_file.stem) + '.cbin')

        return True
    
    
    def clean_up(self):
        
        if (self.session_path / 'raw_ephys_data' / f'{self.this_probe}_preprocessed_temp').is_dir():
            print('\nRemoving temporary preprocessed data files')
            try:
                shutil.rmtree(self.session_path / 'raw_ephys_data'
                              / f'{self.this_probe}_preprocessed_temp')
            except Exception as err:
                print(err)
                print(f'\nWARNING: could not delete temporary preprocessed data folder {self.this_probe}_preprocessed_temp\n')
        return True
        
