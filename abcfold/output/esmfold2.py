from abcfold.output.cofolding_common import SeedSampleOutput


class Esmfold2Output(SeedSampleOutput):
    """
    Object to process the output of an ESMFold2 run.

    ESMFold2 returns results in memory, so abcfold's runner writes them as
    ``esmfold2_results_seed-<seed>/<job>_seed-<seed>_sample-<n>_model.cif``
    alongside ``*_summary_confidences.json`` and ``*_confidences.json``.
    Per-atom pLDDT is stored in the B-factor column on a 0-100 scale.
    """

    results_prefix = "esmfold2_results"
    label = "esmfold2"
    sample_token = "_sample-"
    plddt_is_fraction = False

    def seed_for(self, output_dir, pathway):
        # Runner writes esmfold2_results/esmfold2_results_seed-<seed>/..., so
        # extract the seed from the path parts rather than output_dir.name.
        for part in pathway.parts[::-1]:
            if "_seed-" in part:
                return part.split("_seed-")[-1].split("_")[0]
            if part.startswith("seed-"):
                return part.split("_")[0].replace("seed-", "")
        return super().seed_for(output_dir, pathway)
