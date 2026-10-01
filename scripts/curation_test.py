from pathlib import Path
import spikeinterface.full as si
import spikeglx
from powerpixels import Pipeline

def test_curation(data_path):
    pp = Pipeline(Path('./config/force_qc_settings.json'), Path(data_path))
    # Loop over multiple probes
    raw_probes = spikeglx.get_probes_from_folder(pp.session_path)
    for i, this_probe in enumerate(raw_probes):
        # Set probe paths
        pp.set_probe_paths(this_probe)
        sorting_analyzer = si.load_sorting_analyzer(pp.sorter_path / 'sorting')
        print(sorting_analyzer.get_computable_extensions())
        # sorting_analyzer.compute([
        #     'spiketrain_metrics', 'valid_unit_periods'
        # ])
        
        ml_labels = si.unitrefine_label_units(
            sorting_analyzer = sorting_analyzer,
            noise_neural_classifier="SpikeInterface/UnitRefine_noise_neural_classifier",
            sua_mua_classifier="SpikeInterface/UnitRefine_sua_mua_classifier",
        )

def main():
    data_prefix = Path.home() / "Box/Neuropixels_Sharing/CATGT/"
    data_path = data_prefix / "20260227_LCP02" / 'LC_g0_t0'
    test_curation(data_path)


if __name__ == '__main__':
    main()
