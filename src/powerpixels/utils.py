#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jul  4 11:42:07 2025

By Guido Meijer
"""

import os
import numpy as np
import json
from pathlib import Path
from scipy.signal import medfilt
import seaborn as sns
from spikeinterface import load_sorting_analyzer
from spikeinterface.widgets import plot_sorting_summary


def load_json(json_path) -> dict:
    """
    Read JSON file.

    :param json_path: JSON file path
    :return: JSON dictionary
    :rtype: dict[Any, Any]
    """
    with open(json_path) as f:
        d = json.load(f)
    return d


def dump_json(obj, json_path):
    """
    Write to JSON file.

    :param obj: JSON serializable object
    :param json_path: JSON file path
    """
    with open(json_path, 'w') as f:
        json.dump(obj, f, indent=1)


def threshold_vns_current(current_trace, threshold_ptp=50, floor_percentile=10):
    """
    Thresholds VNS current trace
    :param _slice: samples slice
    :param threshold_percentile: percentile threshold for front detection, defaults to 0.5 * max(current_trace)
    :param floor_percentile: 10% removes the percentile value of the analog trace before
        thresholding. This is to avoid DC offset drift
    :return: int8 array
    """
    fl_pct = 0.
    if floor_percentile:
        fl_pct = np.percentile(current_trace, 10, axis=0)
        current_trace -= fl_pct
    smooth_abs = medfilt(np.abs(current_trace), kernel_size=5)
    threshold = threshold_ptp*np.ptp(smooth_abs)/100
    threshold = max(threshold, 0.08 - fl_pct)
    smooth_abs[np.where(smooth_abs < threshold)] = 0
    smooth_abs[np.where(smooth_abs >= threshold)] = 1
    return np.int8(smooth_abs)


def manual_curation(results_path):
    """
    Launch the manual curation GUI

    Parameters
    ----------
    results_path : Path
        Path to where the final results of the spike sorting is saved.

    Returns
    -------
    None.

    """

    # Transfrom path into Pathlib if necessary
    if isinstance(results_path, str):
        results_path = Path(results_path)

    # Load in sorting analyzer from disk
    sorting_analyzer = load_sorting_analyzer(results_path / 'sorting')

    # Launch manual curation GUI       
    unit_properties = ['Bombcell', 'UnitRefine', 'IBL', 'Kilosort', 'firing_rate', 'rp_violations',
                       'snr', 'amplitude_median', 'presence_ratio']
    _ = plot_sorting_summary(sorting_analyzer=sorting_analyzer, curation=True,
                             displayed_unit_properties=unit_properties,
                             backend='spikeinterface_gui')

    # Extract manual curation labels and save in results folder
    if (results_path / 'sorting' / 'spikeinterface_gui' / 'curation_data.json').is_file():
        with open(results_path / 'sorting' / 'spikeinterface_gui' / 'curation_data.json') as f:
            label_dict = json.load(f)
        if (results_path / 'clusters.manualLabels.npy').is_file():
            manual_labels = np.load(results_path / 'clusters.manualLabels.npy')
        else:
            manual_labels = np.array(['no label'] * sorting_analyzer.unit_ids.shape[0])
        for this_unit in label_dict['manual_labels']:
            manual_labels[sorting_analyzer.unit_ids == this_unit['unit_id']] = this_unit['quality']
        np.save(results_path / 'clusters.manualLabels.npy', manual_labels)


def load_neural_data(sorter_path, histology_path=None, keep_units='all', waves=False):
    """
    Helper function to read in the spike sorting output from the Power Pixels pipeline.

    Parameters
    ----------
    session_path : str
        Full path to the top-level folder of the session.
    probe : str
        Name of the probe to load in.
    histology : bool, optional
        Whether to load the channel location and brain regions from the output of the alignment GUI.
        If False, no brain regions will be provided. The default is False.
    keep_units : str, optional
        Which units to keep
        'all' = keep all units (default)
        'bombcell' = keep units classified as good by Bombcell
        'unitrefine' = keep units classified as good by UnitRefine
        'ibl' = keep units classified as good by IBL metrics
        'kilosort' = keep Kilosort good neurons
        'manual' = keep units manually annotated as good in the GUI
    Returns
    -------
    spikes : dict
        A dictionary containing data per spike
    clusters : dict
        A dictionary containing data per cluster (i.e. neuron)
    channels : dict
        A dictionary containing data per channel
    """

    # Load in spiking data
    spikes = dict()
    spikes['times'] = np.load(sorter_path / 'spikes.times.npy')
    spikes['clusters'] = np.load(sorter_path / 'spikes.clusters.npy')
    spikes['amps'] = np.load(sorter_path / 'spikes.amps.npy')
    spikes['amps'] = np.clip(spikes['amps'], 1e-5, None)  # remove negative spike amplitudes
    spikes['depths'] = np.load(sorter_path / 'spikes.depths.npy')

    # Load in cluster data
    clusters = dict()
    clusters['channels'] = np.load(sorter_path / 'clusters.channels.npy')
    # clusters['depths'] = np.load(sorter_path / 'clusters.depths.npy') #TODO why did I add this?
    # clusters['amps'] = np.load(sorter_path / 'clusters.amps.npy') #TODO why did I add this?
    clusters['cluster_id'] = np.arange(clusters['channels'].shape[0])
    
    if waves:
        waveforms = dict()
        waveforms['waveforms'] = np.load(sorter_path / 'clusters.waveforms.npy')
        waveforms['channels'] = np.load(sorter_path / 'clusters.waveformsChannels.npy')

    # Add cluster qc metrics
    if (sorter_path / 'clusters.bombcellLabels.npy').is_file():
        clusters['bombcell_label'] = np.load(sorter_path / 'clusters.bombcellLabels.npy')
    if (sorter_path / 'clusters.unitrefineLabels.npy').is_file():
        clusters['unitrefine_label'] = np.load(sorter_path / 'clusters.unitrefineLabels.npy')
    elif (sorter_path / 'clusters.MLLabel.npy').is_file():  # legacy
        clusters['unitrefine_label'] = np.load(sorter_path / 'clusters.MLLabel.npy')
    if (sorter_path / 'clusters.iblLabels.npy').is_file():
        clusters['ibl_label'] = np.load(sorter_path / 'clusters.iblLabels.npy')
    elif (sorter_path / 'clusters.IBLLabel.npy').is_file():  # legacy
        clusters['ibl_label'] = np.load(sorter_path / 'clusters.IBLLabel.npy')
    if (sorter_path / 'clusters.kilosortLabels.npy').is_file():
        clusters['kilosort_label'] = np.load(sorter_path / 'clusters.kilosortLabels.npy')
    elif (sorter_path / 'clusters.KSLabel.npy').is_file():  # legacy
        clusters['kilosort_label'] = np.load(sorter_path / 'clusters.KSLabel.npy')
    if (sorter_path / 'clusters.manualLabels.npy').is_file():
        clusters['manual_label'] = np.load(sorter_path / 'clusters.manualLabels.npy')

    # Load in channel data
    channels = dict()
    if histology_path is not None:
        if not (histology_path / 'channel_locations.json').is_file():
            raise Exception('No aligned channel locations found! Set histology to False to load data without brain regions.')

        # Load in alignment GUI output
        with open(histology_path / 'channel_locations.json') as f:
            channel_locations = json.load(f)

        # Add channel information to channel dict        
        brain_region, brain_region_id, x, y, z = [], [], [], [], []
        for i, this_ch in enumerate(channel_locations.keys()):
            if this_ch[:7] != 'channel':
                continue
            brain_region.append(channel_locations[this_ch]['brain_region'])
            brain_region_id.append(channel_locations[this_ch]['brain_region_id'])
            x.append(channel_locations[this_ch]['x'])
            y.append(channel_locations[this_ch]['y'])
            z.append(channel_locations[this_ch]['z'])
        channels['acronym'] = np.array(brain_region)
        channels['atlas_id'] = np.array(brain_region_id)
        channels['x'] = np.array(x)
        channels['y'] = np.array(y)
        channels['z'] = np.array(z)

        # Use the channel location to infer the brain regions of the clusters
        clusters['acronym'] = channels['acronym'][clusters['channels']]

    # Load in the local coordinates of the probe
    local_coordinates = np.load(sorter_path / 'channels.localCoordinates.npy')
    channels['lateral_um'] = local_coordinates[:, 0]
    channels['axial_um'] = local_coordinates[:, 1]

    # Only keep the neurons that are manually labeled as good
    if keep_units == 'all':
        return spikes, clusters, channels
    if keep_units == 'bombcell':
        if 'bombcell_label' not in clusters.keys():
            raise Exception('No Bombcell labels found! Set keep_units to "all" to load all neurons.')
        good_units = np.where(clusters['bombcell_label'] == 1)[0]
    elif keep_units == 'unitrefine':
        if 'unitrefine_label' not in clusters.keys():
            raise Exception('No UnitRefine labels found! Set keep_units to "all" to load all neurons.')
        good_units = np.where(clusters['unitrefine_label'] == 1)[0]
    elif keep_units == 'ibl':
        if 'ibl_label' not in clusters.keys():
            raise Exception('No IBL labels found! Set keep_units to "all" to load all neurons.')
        good_units = np.where(clusters['ibl_label'] == 1)[0]
    elif keep_units == 'kilosort':
        if 'kilosort_label' not in clusters.keys():
            raise Exception('No Kilosort labels found! Set keep_units to "all" to load all neurons.')
        good_units = np.where(clusters['kilosort_label'] == 1)[0]
    elif keep_units == 'manual':
        if 'manual_label' not in clusters.keys():
            raise Exception('No manual cluster labels found! Set keep_units to "all" to load all neurons.')
        good_units = np.where(clusters['manual_label'] == 'good')[0]
    else:
        raise Exception('keep_units shoud be all, bombcell, unitrefine, ibl or manual')

    sp_idx = np.isin(spikes['clusters'], good_units)
    for k in list(spikes.keys()):
        spikes[k] = spikes[k][sp_idx]
    for k in list(clusters.keys()):
        clusters[k] = clusters[k][good_units]
    if histology_path is not None:
        clusters['acronym'] = clusters['acronym'][good_units]
    if waves:
        for k in list(waveforms.keys()):
            waveforms[k] = waveforms[k][good_units]
        return spikes, clusters, channels, waveforms

    return spikes, clusters, channels


def filter_onoff(onsets, offsets):
    if len(offsets) > 0:
        onsets = onsets[onsets < offsets[-1]]
    else:
        onsets = np.array([])
    if len(onsets) > 0:
        offsets = offsets[offsets > onsets[0]]
    else:
        offsets = np.array([])
    return onsets, offsets


def load_trig_times(alf_path):
    di_onset_files = [str(p.name) for p in Path(alf_path).glob('*_onset.times.npy')]
    di = {}
    for onset_file in di_onset_files:
        event = onset_file.replace('_onset.times.npy', '')
        if event in ['vns_current', 'vns_voltage']:
            continue
        offset_file = onset_file.replace('onset', 'offset')
        on = np.load(alf_path / onset_file)
        off = np.load(alf_path / offset_file)
        di[event] = dict(zip(('onsets', 'offsets'), filter_onoff(on, off)))
    
    on = np.load(alf_path / 'vns_train_onset.times.npy')
    off = np.load(alf_path / 'vns_train_offset.times.npy')
    trains = dict(zip(['onsets', 'offsets'], filter_onoff(on, off)))
    
    pulses = {
        'times': np.load(alf_path / 'vns_pulse.times.npy'),
        'train': np.load(alf_path / 'vns_pulse.train.npy'),
        'i_amps': np.load(alf_path / 'vns_current.amps.npy'),
        'v_amps': np.load(alf_path / 'vns_voltage.amps.npy'),
    }
    return di, trains, pulses
